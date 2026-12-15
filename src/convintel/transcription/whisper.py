"""Local ASR with faster-whisper.

Nothing is downloaded at runtime (AGENTS.md rule 11). Unless `model_path` names a directory,
the model is loaded from the local Hugging Face cache at the commit pinned in `PINNED_MODELS`,
provisioned once with `provision_command()`. Without a pin there is no fallback to `main`.
"""

import asyncio
import importlib
import math
import shlex
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from itertools import chain
from pathlib import Path
from threading import Lock
from time import perf_counter
from types import ModuleType
from typing import Literal, Protocol, cast
from urllib.parse import unquote, urlsplit

import av
import numpy as np
from av.error import FFmpegError
from numpy.typing import NDArray
from opentelemetry.trace import Span
from pydantic import BaseModel, ConfigDict, Field

from convintel.contracts import Channel, Conversation, Speaker, Turn
from convintel.errors import TranscriptionError
from convintel.ingest._tracing import private_span
from convintel.telemetry.metrics import ASR_REALTIME_FACTOR


class _Segment(Protocol):
    start: float
    end: float
    text: str
    avg_logprob: float


class _Info(Protocol):
    language: str


class _WhisperModel(Protocol):
    def transcribe(
        self, audio: NDArray[np.float32], *, language: str | None, vad_filter: bool
    ) -> tuple[Iterable[_Segment], _Info]: ...


def _import_backend(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except ImportError:
        raise TranscriptionError(
            "The ASR backend is unavailable. Install it with `uv sync --group ml`."
        ) from None


class PinnedModel(BaseModel):
    """The exact commit of a Hub model and the files that loading it needs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    repo_id: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    revision: str = Field(pattern=r"^[0-9a-f]{40}$")
    files: tuple[str, ...] = Field(min_length=1)


PINNED_MODELS: Mapping[str, PinnedModel] = {
    # Commit read from refs/main of the local HF cache, written on 2026-10-04 by the provisioning
    # behind the README benchmarks; on 2026-12-12 a metadata-only listing showed it is still the
    # repo's main. The files are the four that loading reads; the repo has no
    # preprocessor_config.json.
    "small": PinnedModel(
        repo_id="Systran/faster-whisper-small",
        revision="536b0662742c02347bc0e980a01041f333bce120",
        files=("config.json", "model.bin", "tokenizer.json", "vocabulary.txt"),
    ),
}
"""Model sizes loadable from the HF cache; `WhisperSettings.model_size` accepts only these."""


def provision_command(model_size: str, cache_dir: Path | None = None) -> str:
    """The one-off command that puts the pinned revision of `model_size` in the HF cache."""
    pin = _pinned(model_size)
    command = (
        f"uv run --group ml hf download {pin.repo_id} {' '.join(pin.files)} "
        f"--revision {pin.revision}"
    )
    if cache_dir is not None:
        command += f" --cache-dir {shlex.quote(str(cache_dir))}"
    return command


def _pinned(model_size: str) -> PinnedModel:
    try:
        return PINNED_MODELS[model_size]
    except KeyError:
        raise TranscriptionError(
            f"No pinned revision for ASR model size '{model_size}'; pass a provisioned "
            "directory as WhisperSettings.model_path. See convintel/transcription/README.md."
        ) from None


class WhisperSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # Only sizes with a pin in PINNED_MODELS; a unit test keeps the two in sync.
    model_size: Literal["small"] = "small"
    model_path: Path | None = None
    cache_dir: Path | None = None
    device: Literal["cpu", "cuda"] = "cpu"
    cpu_threads: int = Field(default=4, ge=1)
    language: str | None = Field(default=None, min_length=2)
    stereo_speakers: tuple[Speaker, Speaker] = (Speaker.CUSTOMER, Speaker.AGENT)


class WhisperTranscriber:
    def __init__(self, settings: WhisperSettings | None = None) -> None:
        self.settings = settings or WhisperSettings()
        self._model: _WhisperModel | None = None
        self._device = self.settings.device
        self._lock = Lock()

    async def transcribe(self, audio_uri: str, conversation_id: str) -> Conversation:
        return await asyncio.to_thread(self._transcribe, audio_uri, conversation_id)

    def _resolve_model(self) -> Path:
        path = self.settings.model_path
        if path is None:
            return self._resolve_pinned()
        if not _has_runtime_files(path):
            raise TranscriptionError(
                "ASR weights in WhisperSettings.model_path are missing or incomplete; "
                "see convintel/transcription/README.md."
            )
        return path

    def _resolve_pinned(self) -> Path:
        """Find the pinned snapshot in the local HF cache: a lookup that never reaches the Hub.

        A commit hash is looked up directly under `snapshots/`, never through `refs/main`.
        `allow_patterns` limits huggingface_hub's own completeness check to the pinned files, so
        a cache filled by `provision_command()` is accepted.
        """
        size = self.settings.model_size
        pin = _pinned(size)
        missing = TranscriptionError(
            f"ASR model {size} ({pin.repo_id}@{pin.revision}) is missing or incomplete in the "
            "local Hugging Face cache; provision it with: "
            f"{provision_command(size, self.settings.cache_dir)}"
        )
        hub = _import_backend("huggingface_hub")
        try:
            path = Path(
                hub.snapshot_download(
                    pin.repo_id,
                    revision=pin.revision,
                    allow_patterns=list(pin.files),
                    local_files_only=True,
                    cache_dir=str(self.settings.cache_dir) if self.settings.cache_dir else None,
                    token=False,
                )
            )
        except (OSError, ValueError):
            # LocalEntryNotFoundError is an OSError; the fixed message says how to fix it.
            raise missing from None
        if not all((path / name).is_file() for name in pin.files):
            raise missing
        return path

    def _load_model(self) -> _WhisperModel:
        if self._model is None:
            path = self._resolve_model()
            self._model = cast(
                _WhisperModel,
                _import_backend("faster_whisper").WhisperModel(
                    str(path),
                    device=self._device,
                    compute_type="int8" if self._device == "cpu" else "float16",
                    cpu_threads=self.settings.cpu_threads,
                    local_files_only=True,
                ),
            )
        return self._model

    def _recognize(
        self, channels: tuple[NDArray[np.float32], ...], duration: float
    ) -> tuple[list[Turn], str]:
        model = self._load_model()
        speakers = self.settings.stereo_speakers if len(channels) == 2 else (Speaker.UNKNOWN,)
        turns: list[Turn] = []
        language = self.settings.language or "en"
        for audio, speaker in zip(channels, speakers, strict=True):
            segments, info = model.transcribe(
                audio, language=self.settings.language, vad_filter=True
            )
            for segment in segments:
                text = segment.text.strip()
                if not text:
                    continue
                if (
                    not all(
                        math.isfinite(value)
                        for value in (segment.start, segment.end, segment.avg_logprob)
                    )
                    or not 0 <= segment.start <= segment.end
                    or segment.start > duration
                ):
                    raise TranscriptionError("ASR returned invalid segment metadata.")
                if not turns:
                    language = info.language
                turns.append(
                    Turn(
                        index=len(turns),
                        speaker=speaker,
                        text=text,
                        start_s=segment.start,
                        end_s=min(segment.end, duration),
                        asr_confidence=math.exp(min(segment.avg_logprob, 0)),
                    )
                )
        turns.sort(key=lambda turn: turn.start_s or 0)
        return [
            turn.model_copy(update={"index": index}) for index, turn in enumerate(turns)
        ], language

    def _transcribe(self, audio_uri: str, conversation_id: str) -> Conversation:
        with self._lock, private_span("asr.transcribe") as span:
            start = perf_counter()
            span.set_attribute("conversation.id", conversation_id)
            span.set_attribute("asr.model", self.settings.model_size)
            try:
                channels, duration = _decode_local(audio_uri)
                span.set_attribute("audio.duration_s", duration)
                turns, language = self._recognize_with_fallback(channels, duration, span)
            except (OSError, ValueError, RuntimeError, FFmpegError):
                raise TranscriptionError(
                    "ASR failed to decode audio or run the local model. Check the audio, "
                    "model files and CPU int8 runtime; see convintel/transcription/README.md."
                ) from None
            rtf = (perf_counter() - start) / duration
            span.set_attribute("asr.realtime_factor", rtf)
            span.set_attribute("asr.device", self._device)
            ASR_REALTIME_FACTOR.labels(model=self.settings.model_size).observe(rtf)
            return Conversation(
                id=conversation_id,
                channel=Channel.VOICE,
                started_at=datetime.now(UTC),
                language=language,
                turns=tuple(turns),
                audio_uri=audio_uri,
                metadata={
                    "asr_model": self.settings.model_size,
                    "asr_device": self._device,
                    "audio_duration_s": str(duration),
                    "asr_realtime_factor": str(rtf),
                },
            )

    def _recognize_with_fallback(
        self, channels: tuple[NDArray[np.float32], ...], duration: float, span: Span
    ) -> tuple[list[Turn], str]:
        try:
            return self._recognize(channels, duration)
        except (RuntimeError, ValueError):
            if self._device != "cuda":
                raise
            self._device = "cpu"
            self._model = None
            span.set_attribute("asr.fallback", "cpu_int8")
            return self._recognize(channels, duration)


def _has_runtime_files(path: Path) -> bool:
    # Without tokenizer.json, faster-whisper fetches a tokenizer from the Hub even when loading
    # with local_files_only=True.
    required = ("model.bin", "config.json", "tokenizer.json")
    return all((path / name).is_file() for name in required) and any(
        (path / name).is_file() for name in ("vocabulary.json", "vocabulary.txt")
    )


def _decode_local(audio_uri: str) -> tuple[tuple[NDArray[np.float32], ...], float]:
    uri = urlsplit(audio_uri)
    if (
        uri.scheme not in {"", "file"}
        or uri.netloc not in {"", "localhost"}
        or uri.query
        or uri.fragment
    ):
        raise TranscriptionError("ASR accepts local audio paths or local file:// URIs only.")
    path = Path(unquote(uri.path) if uri.scheme else audio_uri)
    options = {"format_whitelist": "wav,mp3,flac,ogg", "protocol_whitelist": "file"}
    chunks: list[NDArray[np.float32]] = []
    with path.open("rb") as audio, av.open(audio, mode="r", options=options) as container:
        streams = container.streams.audio
        if not streams:
            raise TranscriptionError("Input has no audio stream.")
        count = streams[0].codec_context.channels
        if count not in {1, 2}:
            raise TranscriptionError("Only mono or dual-channel audio is supported.")
        resampler = av.AudioResampler(
            format="fltp", layout="stereo" if count == 2 else "mono", rate=16000
        )
        for frame in chain(container.decode(audio=0), [None]):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().astype(np.float32, copy=False))
    if not chunks:
        raise TranscriptionError("Audio must contain samples.")
    decoded = np.concatenate(chunks, axis=1)
    channels = tuple(decoded[index] for index in range(count))
    duration = len(channels[0]) / 16000
    if not duration:
        raise TranscriptionError("Audio must contain samples.")
    return channels, duration
