"""Gate between an `audio_uri` and the transcriber (issue #17).

The transcriber decodes the whole file to float32 PCM in memory, so anything that reaches it
must be a regular file inside the spool directory, small enough on disk and short enough by its
container header. Every check happens before a single frame is decoded.
"""

import logging
import math
import os
import stat
import time
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlsplit

import av
from av.error import FFmpegError

from convintel.errors import ConvIntelError

# Twilio dual-channel 8 kHz 16-bit WAV is ~115 MB per hour; one hour is the ceiling.
MAX_AUDIO_BYTES = 128 * 1024 * 1024
MAX_AUDIO_DURATION_S = 3600.0
SPOOL_DIR = Path("var/spool/audio")
# Raw audio is unredacted PII; anything a request did not clean up lives at most this long.
AUDIO_SPOOL_TTL_S = 24 * 3600.0

# Same demuxers and protocol the transcriber allows, so probing cannot reach further than decoding.
_PROBE_OPTIONS = {"format_whitelist": "wav,mp3,flac,ogg", "protocol_whitelist": "file"}

_logger = logging.getLogger(__name__)

AudioRejection = Literal[
    "outside_spool", "not_found", "too_large", "too_long", "invalid_duration", "unreadable"
]


class AudioRejectedError(ConvIntelError):
    """The audio failed a spool check. `reason` is a fixed code, safe to return to clients."""

    def __init__(self, reason: AudioRejection) -> None:
        super().__init__(reason)
        self.reason: AudioRejection = reason


class AudioSpool:
    def __init__(
        self,
        root: Path = SPOOL_DIR,
        *,
        max_bytes: int = MAX_AUDIO_BYTES,
        max_duration_s: float = MAX_AUDIO_DURATION_S,
    ) -> None:
        self.root = root.resolve()
        self.max_bytes = max_bytes
        self.max_duration_s = max_duration_s

    def check_duration(self, duration_s: float) -> None:
        # NaN compares false against everything, so the limit check alone would accept it.
        if not math.isfinite(duration_s) or duration_s < 0:
            raise AudioRejectedError("invalid_duration")
        if duration_s > self.max_duration_s:
            raise AudioRejectedError("too_long")

    def resolve(self, audio_uri: str) -> Path:
        """Return the real path of a spooled audio file, or raise `AudioRejectedError`.

        Symlinks are resolved before the confinement check, so a link inside the spool that
        points outside it is rejected like a `..` path.
        """
        uri = urlsplit(audio_uri)
        if (
            uri.scheme not in {"", "file"}
            or uri.netloc not in {"", "localhost"}
            or uri.query
            or uri.fragment
        ):
            raise AudioRejectedError("outside_spool")
        raw = Path(unquote(uri.path) if uri.scheme else audio_uri)
        # Confinement is checked before existence so responses never reveal what exists
        # outside the spool.
        try:
            path = (raw if raw.is_absolute() else self.root / raw).resolve()
        except (OSError, RuntimeError):
            raise AudioRejectedError("outside_spool") from None
        if not path.is_relative_to(self.root):
            raise AudioRejectedError("outside_spool")
        try:
            path = path.resolve(strict=True)
            info = path.stat()
        except (OSError, RuntimeError):
            raise AudioRejectedError("not_found") from None
        if not path.is_relative_to(self.root):
            raise AudioRejectedError("outside_spool")
        if not stat.S_ISREG(info.st_mode):
            raise AudioRejectedError("not_found")
        if info.st_size > self.max_bytes:
            raise AudioRejectedError("too_large")
        duration = _probe_duration_s(path)
        if duration is None:
            raise AudioRejectedError("unreadable")
        self.check_duration(duration)
        return path

    def discard(self, path: Path) -> bool:
        """Delete a file the API itself placed in the spool; `True` if one was removed.

        Only a regular file whose real directory is inside the spool is removed. The last path
        component is never followed, so a symlink (to anything) is left alone and its target
        is never touched.
        """
        candidate = path if path.is_absolute() else self.root / path
        target = candidate.parent.resolve() / candidate.name
        if not target.parent.is_relative_to(self.root):
            return False
        try:
            if not stat.S_ISREG(target.lstat().st_mode):
                return False
            target.unlink()
        except FileNotFoundError:
            return False
        return True


def sweep_spool(
    spool: AudioSpool, ttl_s: float = AUDIO_SPOOL_TTL_S, *, now: float | None = None
) -> int:
    """Delete regular files in the spool last modified more than `ttl_s` ago; return the count.

    The safety net for recordings a crash or a failed fetch left behind. Symlinks are neither
    followed (files or directories) nor deleted, so nothing outside the spool can be reached.
    """
    cutoff = (time.time() if now is None else now) - ttl_s
    removed = failed = 0
    for directory, _dirs, files in os.walk(spool.root, followlinks=False):
        for name in files:
            path = Path(directory, name)
            try:
                info = path.lstat()
                if stat.S_ISREG(info.st_mode) and info.st_mtime < cutoff:
                    path.unlink()
                    removed += 1
            except FileNotFoundError:
                continue
            except OSError:
                failed += 1
    if failed:
        # Counts only: spool file names are not guaranteed to be free of identifiers.
        _logger.warning("Spool sweep could not delete %d expired files", failed)
    return removed


def _probe_duration_s(path: Path) -> float | None:
    """Duration from container/stream headers only; `None` when the file does not declare one."""
    try:
        with path.open("rb") as audio, av.open(audio, mode="r", options=_PROBE_OPTIONS) as box:
            if box.duration is not None:
                return box.duration / av.time_base
            streams = box.streams.audio
            if streams and streams[0].duration is not None and streams[0].time_base is not None:
                return float(streams[0].duration * streams[0].time_base)
    except (OSError, ValueError, FFmpegError):
        return None
    return None
