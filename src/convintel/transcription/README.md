# Local ASR with faster-whisper

`WhisperTranscriber` satisfies the frozen `Transcriber` contract and returns `Conversation`.
It is not an analysis operator and does not return `OperatorResult`. There is no pyannote,
HTTP endpoints, recording downloads, or Prometheus metric declarations in this module.

## Installation and configuration

```bash
uv sync
```

The standard environment allows importing ingest/transcription and running all unit tests
without faster-whisper, CTranslate2, or torch. The real backend is imported lazily following
the T02 pattern. For inference, on both CPU and CUDA, install the existing opt-in group:

```bash
uv sync --group ml
```

Without the backend, a real request fails with `TranscriptionError` and the install command.
Options are constructor arguments, grouped in the `WhisperSettings` Pydantic model:

```python
from pathlib import Path
from convintel.transcription import WhisperSettings, WhisperTranscriber

transcriber = WhisperTranscriber(WhisperSettings(model_path=Path("models/whisper-small")))
conversation = await transcriber.transcribe("/srv/audio/call.wav", "call-001")
```

Defaults: `small`, CPU `int8`, four threads, auto-detected language. Options: `model_size`
(`tiny`, `base`, `small`, `medium`, `large-v3`), `model_path`, `cache_dir`, `device`,
`cpu_threads`, `language`, `stereo_speakers`. The weights must match `model_size`.
No global settings or environment variables were added. Follow-up T12:
**wire WhisperSettings to env** when building the application endpoint/composition.

## Explicit provisioning: once, before serving

From the root directory, this command **intentionally downloads** the `small` model to the
known directory `models/whisper-small`, ignored by Git. It is not run from runtime or tests:

```bash
uv run --group ml python -c "from faster_whisper.utils import download_model; download_model('small', output_dir='models/whisper-small', use_auth_token=False)"
```

Pass that path via `WhisperSettings(model_path=Path("models/whisper-small"))`. In
production, provision and mount the directory read-only before accepting requests.
If `model_path` is omitted, the model is only looked up in the local cache, never on the Internet.

`model.bin`, `config.json`, `tokenizer.json`, and `vocabulary.json` or `vocabulary.txt` are
required before constructing the backend. `preprocessor_config.json` is optional: the official
`small` snapshot does not include it and faster-whisper uses local defaults. The tokenizer is
mandatory: faster-whisper may try to download it if missing even with `local_files_only=True`.
Cache lookup and constructor always use local loading; local Hugging Face tokens are not used.
If required files are missing, a provisioning error is raised.

## Audio, roles, and privacy

Local paths and local `file://` URIs are accepted, mono or stereo WAV/MP3/FLAC/OGG. PyAV
resamples to 16 kHz while preserving channels. The demuxer/protocol allowlist rejects
playlists and native network requests; `RecordingUrl` URLs are not downloaded. Empty,
invalid, or more-than-two-channel inputs fail with `TranscriptionError`.

- Stereo: left → `customer`, right → `agent`, with `stereo_speakers` configurable
  according to the actual Twilio call direction. Mono → `unknown`, without fabricating diarization.
- One turn per non-empty segment, stable chronological order, consecutive indices, and
  audio-relative timestamps. Overlaps are allowed.
- `asr_confidence = exp(avg_logprob)` clamped to [0,1]: geometric approximation of the
  segment's token probabilities, not a calibrated probability. Segments are not merged.
- Silence → conversation with no turns. VAD uses the ONNX model bundled in faster-whisper, with
  no download. The first channel with text determines the language.
- `redacted=False`. Do not log the full conversation or skip T02. `started_at` corresponds to
  the production of the standalone ASR result; T12 will preserve the original start time and
  metadata, enforce audio limits, and download authenticated recordings.

Loading is reused per instance. Decoding and inference run off the event loop with
`asyncio.to_thread`; a lock in the worker serializes model access even if a coroutine is
cancelled. Cancelling the wait does not interrupt CTranslate2.

## CPU, CUDA, and observability

CPU `int8` is the default. `device="cuda"` requests float16. A `RuntimeError` or `ValueError`
during loading/iteration triggers a single full retry on CPU int8, discarding partial results
and keeping CPU for future calls. The span records `asr.fallback=cpu_int8`, not the original
exception. A native failure that terminates the process is not recoverable through this
mechanism; CUDA integration runs separately from CPU.

The `asr.transcribe` span includes `conversation.id`, `asr.model`, `audio.duration_s`,
`asr.device`, `asr.realtime_factor`; never text, paths, URLs, or exception events.
Failures set ERROR status. The shared histogram `convintel.telemetry.metrics.ASR_REALTIME_FACTOR`,
label `model`, is observed once per successful transcription and never on failure. No other
histogram is declared or registered.

RTF = (decoding + loading + inference) / actual file duration. Work across both channels is
divided by a single duration, not twice the duration. Cold includes loading; warm reuses the
instance. Does not include waiting for the lock. Metadata contains model, effective device,
duration, and RTF. A single test case does not prove the p95 < 0.5 SLO.

## Tests and reproducible benchmark

Unit tests generate mono/stereo tones and mock the backend, with blocked sockets, in-memory
spans, and Prometheus count/sum checks. They also verify lazy imports, missing weights/tokenizer,
lazy errors, CUDA fallback, and `.env` isolation.

Integration tests use the public JFK fixture versioned in `tests/fixtures/audio/jfk.wav`.
`PROVENANCE.md` documents source, public domain status, conversion, and hashes. `generate.py`
locally creates ten seconds of stereo: [0,5) of the speech on the left, [6,11) on the right,
with silence in the other half of each channel. These are fragments of the same speaker, not two
people. No TTS, network, or downloads are required during any test.

```bash
uv sync
uv run ruff check .
uv run ruff format --check .
uv run pyright
uv run pytest -q
uv lock --check
uv sync --group ml
uv run --group ml pytest -m 'integration and not gpu' tests/transcription -s -rs
uv run --group ml pytest -m 'integration and gpu' tests/transcription -s -rs
```

Integration tests check turns from both channels and print cold/warm RTF, requested/effective
device, four threads, and `language=en`. Without `ml`, they are skipped via `pytest.importorskip`;
without pre-provisioned weights in `models/whisper-small`, they are skipped with an explicit
reason. `--asr-model-path=/local/path` allows another path; if incomplete, it fails.

## Real results (2026-10-04)

WSL2/Linux, Python 3.12.3, Ryzen 9 8940HX, RTX 5060 Laptop (sm_120, 8151 MiB), driver 592.82.
Backend faster-whisper 1.2.1 / CTranslate2 4.8.2, four CTranslate2 threads, language `en`, and
ten-second stereo JFK fixture. One cold/warm measurement per independent run:

| Request | Effective device | Cold RTF | Warm RTF |
| --- | --- | --- | --- |
| CPU int8 | CPU | 0.339061 | 0.200608 |
| CUDA float16, environment without loader adjustment | CPU (fallback) | 0.363580 | 0.192315 |
| CUDA float16, explicit cuBLAS/cuDNN paths | CUDA | 0.839915 | 0.036978 |

On the first CUDA attempt, CTranslate2 detected a GPU, announced float16, and loaded the model,
but when iterating segments it raised exactly:
`RuntimeError: Library libcublas.so.12 is not found or cannot be loaded`.
The fallback worked; its timings are not GPU performance. The libraries were already installed
by torch in `ml`, but were not on CTranslate2's loader path.
It was not a demonstrated sm_120 kernel failure.

The second attempt passed on CUDA with this process-scoped adjustment, without installing
additional packages or modifying global configuration (paths for the repo's Python 3.12 environment):

```bash
LD_LIBRARY_PATH="$PWD/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:$PWD/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
uv run --group ml pytest -m 'integration and gpu' tests/transcription --asr-model-path=models/whisper-small -s -rs
```

Both channels produced turns in all three cases. Cold is the first inference of an instance,
including model and VAD loading; the faster-whisper module was already imported by
`pytest.importorskip`. Warm reuses the instance. This is not a p95 measurement or a universal
GPU compatibility guarantee; only this hardware and version combination was verified.

## Justified dependencies

| Package | Group | Reason |
| --- | --- | --- |
| faster-whisper | ml | Real CTranslate2 backend, optional and lazy; unit tests do not need it. |
| av | base | Real audio decoding/resampling with allowlist, also in unit tests without ml. |
| numpy | base | Planar PCM and channel separation, used directly without ml. |
| twilio | base | Official webhook signature validator, used without external services. |

CTranslate2 and ONNX Runtime are transitive dependencies of faster-whisper. soundfile is not needed.
The OTel API/SDK dependencies from main are preserved without downgrade, and no torch/CUDA are
added outside the existing `ml` group. Dependencies and the lockfile are managed with `uv add`/`uv lock`.
