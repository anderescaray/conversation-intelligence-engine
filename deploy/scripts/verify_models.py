"""Build-time verification of pinned ML models, prompts, and offline/privacy invariants.

Designed to run as a mandatory `RUN` step in the FINAL non-root runtime stage of
`deploy/Dockerfile` / `deploy/Dockerfile.gpu` (issue #64) and in CI offline smoke tests
(`docker run --network none`), failing the build before an image is published if any pinned
weight file is missing, empty, unexpected (shadowing), symlink-escaped, or corrupted.

Reads model pins directly from `convintel` (`PINNED_MODELS`) so verification never drifts from
runtime code. Never touches the network.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import socket
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from convintel.llm.prompts import load_prompt
from convintel.operators.intent.bundle import (
    META_FILE,
    IntentModelUnavailableError,
    read_bundle_meta,
)
from convintel.operators.pii.engine import DEFAULT_SPACY_MODEL
from convintel.operators.sentiment.model import (
    DEFAULT_MODEL_ID as SENTIMENT_MODEL_ID,
)
from convintel.operators.sentiment.model import (
    PINNED_MODELS as SENTIMENT_PINNED_MODELS,
)
from convintel.transcription.whisper import PINNED_MODELS as WHISPER_PINNED_MODELS

# Verified LFS sha256 digests for pinned Whisper artifacts (issue #64, PR #63).
WHISPER_PINNED_SHA256: Mapping[str, Mapping[str, str]] = {
    "small": {
        "model.bin": "3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671",
    },
}

_REQUIRED_PROMPTS: tuple[tuple[str, int], ...] = (
    ("summary", 1),
    ("intent_verifier", 1),
)

_HASH_CHUNK_BYTES = 1024 * 1024  # 1 MiB


class VerificationError(RuntimeError):
    """A build-time artifact or offline/privacy invariant failed verification."""


def sha256_file(path: Path) -> str:
    """Stream-hash a file without loading multi-hundred-MB weights into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def load_sha256_manifest(path: Path) -> dict[str, str]:
    """Load a JSON `{filename: sha256_hex}` manifest for optional extra digest checks."""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VerificationError(
            f"unreadable sha256 manifest {path}: {type(exc).__name__}"
        ) from None
    if not isinstance(raw, dict) or not all(
        isinstance(k, str) and isinstance(v, str) and len(v) == 64 for k, v in raw.items()
    ):
        raise VerificationError(
            f"invalid sha256 manifest {path}: expected mapping of filename -> 64-hex sha256"
        )
    return {k: v.lower() for k, v in raw.items()}


def _hf_snapshot_dir(hf_home: Path, repo_id: str, revision: str) -> Path:
    hub_dir = hf_home / "hub"
    repo_folder = f"models--{repo_id.replace('/', '--')}"
    return hub_dir / repo_folder / "snapshots" / revision


def _assert_safe_regular_file(
    root: Path,
    filename: str,
    *,
    allowed_symlink_roots: Sequence[Path] | None = None,
) -> Path:
    """Confirm `root / filename` exists, is non-empty, not a broken symlink, and confined.

    For HF cache snapshots (`snapshots/<rev>/*`), symlinks must resolve strictly inside either
    `snapshots/<rev>` itself or `models--.../blobs/` (never `refs/` or other revisions).
    For plain directories (`--whisper-model-path`, `--intent-bundle`), symlinks must stay inside
    `root`.
    """
    candidate = root / filename
    if candidate.is_symlink() and not candidate.exists():
        raise VerificationError(f"broken symlink for required file: {candidate}")
    if not candidate.exists():
        raise VerificationError(f"missing required file: {candidate}")
    resolved = candidate.resolve(strict=True)
    roots = [r.resolve(strict=True) for r in (allowed_symlink_roots or (root,))]
    if not any(resolved.is_relative_to(allowed) for allowed in roots):
        raise VerificationError(
            f"file {candidate} resolves outside allowed directories {[str(r) for r in roots]}"
        )
    if not resolved.is_file():
        raise VerificationError(f"required entry is not a regular file: {candidate}")
    if resolved.stat().st_size == 0:
        raise VerificationError(f"required file is empty (0 bytes): {candidate}")
    return resolved


def _assert_no_unexpected_files(
    directory: Path,
    expected_files: Sequence[str],
    *,
    allow_hf_local_dir_cache: bool = False,
) -> None:
    """Reject shadow files (e.g. unverified `model.safetensors` or `preprocessor_config.json`)."""
    expected = set(expected_files)
    actual = {entry.name for entry in directory.iterdir()}
    if allow_hf_local_dir_cache:
        actual.discard(".cache")
    extra = sorted(actual - expected)
    if extra:
        raise VerificationError(f"unexpected files in {directory}: {', '.join(extra)}")


def verify_whisper_dir(
    directory: Path,
    *,
    model_size: str = "small",
    allowed_symlink_roots: Sequence[Path] | None = None,
    expected_sha256: Mapping[str, str] | None = None,
    allow_hf_local_dir_cache: bool = True,
) -> dict[str, Any]:
    """Verify a Whisper `model_path` or HF snapshot directory against `PINNED_MODELS` (#64)."""
    if model_size not in WHISPER_PINNED_MODELS:
        raise VerificationError(f"unpinned Whisper model size: {model_size!r}")
    pin = WHISPER_PINNED_MODELS[model_size]
    if not directory.is_dir():
        raise VerificationError(f"Whisper model directory does not exist: {directory}")

    if expected_sha256 is not None:
        digests = expected_sha256
    else:
        if model_size not in WHISPER_PINNED_SHA256:
            raise VerificationError(f"no pinned sha256 digests registered for Whisper {model_size}")
        digests = WHISPER_PINNED_SHA256[model_size]

    _assert_no_unexpected_files(
        directory, pin.files, allow_hf_local_dir_cache=allow_hf_local_dir_cache
    )

    verified_digests: dict[str, str] = {}
    for name in pin.files:
        resolved = _assert_safe_regular_file(
            directory, name, allowed_symlink_roots=allowed_symlink_roots
        )
        if name in digests:
            actual = sha256_file(resolved)
            expected = digests[name].lower()
            if actual != expected:
                raise VerificationError(
                    f"Whisper {name} sha256 mismatch: expected {expected}, got {actual}"
                )
            verified_digests[name] = actual

    return {
        "status": "ok",
        "model_size": model_size,
        "repo_id": pin.repo_id,
        "revision": pin.revision,
        "directory": str(directory),
        "files_checked": list(pin.files),
        "sha256": verified_digests,
    }


def verify_whisper_hf_cache(
    hf_home: Path,
    *,
    model_size: str = "small",
    expected_sha256: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Verify the pinned Whisper snapshot inside an HF cache root."""
    if model_size not in WHISPER_PINNED_MODELS:
        raise VerificationError(f"unpinned Whisper model size: {model_size!r}")
    pin = WHISPER_PINNED_MODELS[model_size]
    repo_root = hf_home / "hub" / f"models--{pin.repo_id.replace('/', '--')}"
    snapshot = _hf_snapshot_dir(hf_home, pin.repo_id, pin.revision)
    blobs_dir = repo_root / "blobs"
    allowed_roots = [snapshot, blobs_dir] if blobs_dir.is_dir() else [snapshot]
    return verify_whisper_dir(
        snapshot,
        model_size=model_size,
        allowed_symlink_roots=allowed_roots,
        expected_sha256=expected_sha256,
        allow_hf_local_dir_cache=False,
    )


def verify_sentiment_hf_cache(
    hf_home: Path,
    *,
    model_id: str = SENTIMENT_MODEL_ID,
    expected_sha256: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Verify the pinned Sentiment snapshot inside an HF cache root (#45)."""
    if model_id not in SENTIMENT_PINNED_MODELS:
        raise VerificationError(f"unpinned Sentiment model id: {model_id!r}")
    pin = SENTIMENT_PINNED_MODELS[model_id]
    repo_root = hf_home / "hub" / f"models--{model_id.replace('/', '--')}"
    snapshot = _hf_snapshot_dir(hf_home, model_id, pin.revision)
    if not snapshot.is_dir():
        raise VerificationError(f"Sentiment snapshot directory does not exist: {snapshot}")

    _assert_no_unexpected_files(snapshot, pin.files, allow_hf_local_dir_cache=False)

    blobs_dir = repo_root / "blobs"
    allowed_roots = [snapshot, blobs_dir] if blobs_dir.is_dir() else [snapshot]

    verified_digests: dict[str, str] = {}
    for name in pin.files:
        resolved = _assert_safe_regular_file(snapshot, name, allowed_symlink_roots=allowed_roots)
        if expected_sha256 and name in expected_sha256:
            actual = sha256_file(resolved)
            expected = expected_sha256[name].lower()
            if actual != expected:
                raise VerificationError(
                    f"Sentiment {name} sha256 mismatch: expected {expected}, got {actual}"
                )
            verified_digests[name] = actual

    return {
        "status": "ok",
        "model_id": model_id,
        "revision": pin.revision,
        "directory": str(snapshot),
        "files_checked": list(pin.files),
        "sha256": verified_digests,
    }


def verify_intent_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Verify a baked local Intent DistilBERT bundle (eliminates MLflow runtime race #20)."""
    if not bundle_dir.is_dir():
        raise VerificationError(f"Intent bundle directory does not exist: {bundle_dir}")

    _assert_safe_regular_file(bundle_dir, META_FILE)
    try:
        meta = read_bundle_meta(bundle_dir)
    except IntentModelUnavailableError as exc:
        raise VerificationError(f"invalid intent bundle metadata: {exc}") from None

    config_path = _assert_safe_regular_file(bundle_dir, "config.json")
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise VerificationError(f"unreadable intent config.json: {type(exc).__name__}") from None
    if not isinstance(config, dict):
        raise VerificationError("intent config.json must be a JSON object")

    raw_num_labels = config.get("num_labels")
    raw_id2label = config.get("id2label")
    if raw_num_labels is None and raw_id2label is None:
        raise VerificationError("intent config.json must declare 'num_labels' or 'id2label'")

    if raw_num_labels is not None:
        if isinstance(raw_num_labels, bool) or not isinstance(raw_num_labels, int):
            raise VerificationError(f"invalid num_labels in config.json: {raw_num_labels!r}")
        if raw_num_labels != len(meta.labels):
            raise VerificationError(
                f"Intent bundle mismatch: config.json declares {raw_num_labels} labels, "
                f"intent_meta.json declares {len(meta.labels)}"
            )

    if raw_id2label is not None:
        if not isinstance(raw_id2label, dict):
            raise VerificationError("invalid id2label in config.json: expected JSON object")
        if len(raw_id2label) != len(meta.labels):
            raise VerificationError(
                f"Intent bundle mismatch: config.json id2label has {len(raw_id2label)} labels, "
                f"intent_meta.json declares {len(meta.labels)}"
            )
        for index, expected_label in enumerate(meta.labels):
            actual_label = raw_id2label.get(str(index))
            if actual_label != expected_label:
                raise VerificationError(
                    f"Intent bundle label order mismatch at index {index}: "
                    f"config.json has {actual_label!r}, intent_meta.json has {expected_label!r}"
                )

    weight_candidates = ("model.safetensors", "pytorch_model.bin")
    present_weights = [
        name
        for name in weight_candidates
        if (bundle_dir / name).exists() or (bundle_dir / name).is_symlink()
    ]
    if not present_weights:
        raise VerificationError(
            f"Intent bundle at {bundle_dir} is missing weights ({', '.join(weight_candidates)})"
        )
    for weight_name in present_weights:
        _assert_safe_regular_file(bundle_dir, weight_name)

    vocab_candidates = ("tokenizer.json", "vocab.txt")
    present_vocab = [
        name
        for name in vocab_candidates
        if (bundle_dir / name).exists() or (bundle_dir / name).is_symlink()
    ]
    if not present_vocab:
        raise VerificationError(
            f"Intent bundle at {bundle_dir} is missing tokenizer vocab "
            f"({', '.join(vocab_candidates)})"
        )
    for tok_name in (*present_vocab, "tokenizer_config.json"):
        path = bundle_dir / tok_name
        if path.exists() or path.is_symlink():
            _assert_safe_regular_file(bundle_dir, tok_name)

    return {
        "status": "ok",
        "directory": str(bundle_dir),
        "num_labels": len(meta.labels),
        "temperature": meta.temperature,
        "threshold": meta.threshold,
        "weight_files": present_weights,
        "dataset_version": meta.dataset_version,
    }


def verify_spacy_model(model_name: str = DEFAULT_SPACY_MODEL) -> dict[str, Any]:
    """Verify the pinned spaCy NER package is installed (no runtime downloads)."""
    try:
        spacy_util = importlib.import_module("spacy.util")
    except ModuleNotFoundError as exc:
        raise VerificationError(f"spaCy is not installed: {exc}") from None
    if not spacy_util.is_package(model_name):
        raise VerificationError(f"spaCy model {model_name!r} is not installed")
    return {"status": "ok", "model": model_name}


def verify_prompts(prompts_dir: Path | None = None) -> dict[str, Any]:
    """Verify versioned YAML prompt files resolve and parse cleanly."""
    loaded: list[str] = []
    for name, version in _REQUIRED_PROMPTS:
        try:
            prompt = load_prompt(name, version, root=prompts_dir)
        except Exception as exc:
            raise VerificationError(f"prompt {name}/v{version} failed to load: {exc}") from None
        loaded.append(prompt.id)
    return {"status": "ok", "prompts": loaded}


def verify_offline_tldextract() -> dict[str, Any]:
    """Prove `tldextract` extracts an email domain with all IP sockets blocked (#47).

    Checks both the fresh `TLDExtract()` configuration and the module-level `tldextract.extract()`
    singleton used by Presidio's `EmailRecognizer.validate_result()`.
    """
    urls_env = os.environ.get("TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS")
    if urls_env is None or urls_env.strip() != "":
        raise VerificationError(
            "TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS must be set to '' in production images (#47)"
        )
    cache_env = os.environ.get("TLDEXTRACT_CACHE")
    if cache_env != "":
        raise VerificationError(
            "TLDEXTRACT_CACHE must be set to '' in production images to prevent disk cache writes"
        )

    orig_connect = socket.socket.connect
    orig_connect_ex = socket.socket.connect_ex
    orig_getaddrinfo = socket.getaddrinfo

    def _block_network(*_args: Any, **_kwargs: Any) -> Any:
        raise VerificationError("unexpected network call attempted during tldextract offline check")

    socket.socket.connect = _block_network  # type: ignore[method-assign]
    socket.socket.connect_ex = _block_network  # type: ignore[method-assign]
    socket.getaddrinfo = _block_network  # type: ignore[assignment]
    try:
        tldextract = importlib.import_module("tldextract")
        extractor = tldextract.TLDExtract()
        if extractor.suffix_list_urls:
            raise VerificationError(
                f"tldextract still has remote suffix_list_urls: {extractor.suffix_list_urls}"
            )
        if extractor._cache.enabled:
            raise VerificationError("tldextract disk cache is still enabled")

        # Also check Presidio's actual call site (`tldextract.extract`) when singleton matches env.
        singleton = tldextract.tldextract.TLD_EXTRACTOR
        if singleton.suffix_list_urls or singleton._cache.enabled:
            raise VerificationError(
                "module-level tldextract.TLD_EXTRACTOR has remote URLs or disk cache enabled "
                "(ensure TLDEXTRACT_* env vars are set before importing tldextract)"
            )
        result = tldextract.extract("alice@example.co.uk")
        if result.fqdn != "example.co.uk":
            raise VerificationError(f"unexpected tldextract result: {result!r}")
    finally:
        socket.socket.connect = orig_connect  # type: ignore[method-assign]
        socket.socket.connect_ex = orig_connect_ex  # type: ignore[method-assign]
        socket.getaddrinfo = orig_getaddrinfo  # type: ignore[assignment]

    return {
        "status": "ok",
        "suffix_list_urls": [],
        "disk_cache_enabled": False,
        "sample_fqdn": "example.co.uk",
    }


def verify_privacy_env() -> dict[str, Any]:
    """Verify offline HF flags and fail-closed OpenInference TraceConfig (#54, F13)."""
    if os.environ.get("HF_HUB_OFFLINE") != "1":
        raise VerificationError("HF_HUB_OFFLINE must be '1' in production images")
    if os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise VerificationError("TRANSFORMERS_OFFLINE must be '1' in production images")

    try:
        oi_config = importlib.import_module("openinference.instrumentation.config")
    except ModuleNotFoundError as exc:
        raise VerificationError(f"openinference-instrumentation is not installed: {exc}") from None

    trace_cfg = oi_config.TraceConfig()
    if trace_cfg.hide_inputs is not True or trace_cfg.hide_outputs is not True:
        raise VerificationError(
            "OpenInference TraceConfig is not hiding LLM payloads "
            f"(hide_inputs={trace_cfg.hide_inputs!r}, hide_outputs={trace_cfg.hide_outputs!r}); "
            "set OPENINFERENCE_HIDE_INPUTS='true' and OPENINFERENCE_HIDE_OUTPUTS='true' "
            "(note: '1' silently fails open to False)"
        )
    return {
        "status": "ok",
        "hf_hub_offline": True,
        "transformers_offline": True,
        "openinference_hide_inputs": True,
        "openinference_hide_outputs": True,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify pinned ML models, prompts, and offline/privacy invariants at image build time."
        )
    )
    parser.add_argument(
        "--hf-home",
        type=Path,
        default=None,
        help="HF_HOME directory containing pinned Sentiment and/or Whisper snapshots.",
    )
    parser.add_argument(
        "--whisper-model-path",
        type=Path,
        default=None,
        help="Explicit Whisper model_path directory to verify against the pin and sha256 (#64).",
    )
    parser.add_argument(
        "--whisper-sha256-manifest",
        type=Path,
        default=None,
        help="Optional JSON {filename: sha256} manifest overriding/extending Whisper digests.",
    )
    parser.add_argument(
        "--sentiment-sha256-manifest",
        type=Path,
        default=None,
        help="Optional JSON {filename: sha256} manifest for Sentiment snapshot files.",
    )
    parser.add_argument(
        "--skip-whisper",
        action="store_true",
        help="Explicitly skip Whisper verification (e.g. API-only image without ASR).",
    )
    parser.add_argument(
        "--skip-sentiment",
        action="store_true",
        help="Explicitly skip Sentiment verification (e.g. runtime-base smoke target).",
    )
    parser.add_argument(
        "--intent-bundle",
        type=Path,
        default=None,
        help="Baked local Intent DistilBERT bundle directory to verify.",
    )
    parser.add_argument(
        "--check-spacy",
        action="store_true",
        help="Verify that the pinned spaCy model (en_core_web_lg) is installed.",
    )
    parser.add_argument(
        "--check-prompts",
        action="store_true",
        help="Verify that required prompt YAML files resolve and validate.",
    )
    parser.add_argument(
        "--prompts-dir",
        type=Path,
        default=None,
        help="Optional override directory for prompt YAML verification.",
    )
    parser.add_argument(
        "--check-offline-tldextract",
        action="store_true",
        help=(
            "Verify tldextract works with sockets blocked, "
            "TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS='', and TLDEXTRACT_CACHE=''."
        ),
    )
    parser.add_argument(
        "--check-privacy-env",
        action="store_true",
        help=(
            "Verify HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1, and OpenInference TraceConfig "
            "hide_inputs/hide_outputs=True (#54)."
        ),
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON report to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    checks: dict[str, Any] = {}
    errors: list[str] = []

    def _run(label: str, fn: Any) -> None:
        try:
            checks[label] = fn()
        except VerificationError as exc:
            errors.append(f"{label}: {exc}")
            checks[label] = {"status": "failed", "error": str(exc)}

    # Fail closed: require either a model location or an explicit --skip-* opt-out.
    if not args.skip_whisper:
        whisper_digests: Mapping[str, str] | None = None
        if args.whisper_sha256_manifest is not None:
            _run("whisper_manifest", lambda: load_sha256_manifest(args.whisper_sha256_manifest))
            manifest = checks.get("whisper_manifest")
            if isinstance(manifest, dict) and "error" not in manifest:
                whisper_digests = checks.pop("whisper_manifest")
        if args.whisper_model_path is not None:
            _run(
                "whisper",
                lambda: verify_whisper_dir(
                    args.whisper_model_path, expected_sha256=whisper_digests
                ),
            )
        elif args.hf_home is not None:
            _run(
                "whisper",
                lambda: verify_whisper_hf_cache(args.hf_home, expected_sha256=whisper_digests),
            )
        else:
            errors.append(
                "whisper: pass --hf-home or --whisper-model-path, or opt out with --skip-whisper"
            )
            checks["whisper"] = {
                "status": "failed",
                "error": "missing --hf-home/--whisper-model-path (or --skip-whisper)",
            }

    if not args.skip_sentiment:
        sentiment_digests: Mapping[str, str] | None = None
        if args.sentiment_sha256_manifest is not None:
            _run(
                "sentiment_manifest",
                lambda: load_sha256_manifest(args.sentiment_sha256_manifest),
            )
            manifest = checks.get("sentiment_manifest")
            if isinstance(manifest, dict) and "error" not in manifest:
                sentiment_digests = checks.pop("sentiment_manifest")
        if args.hf_home is not None:
            _run(
                "sentiment",
                lambda: verify_sentiment_hf_cache(args.hf_home, expected_sha256=sentiment_digests),
            )
        else:
            errors.append("sentiment: pass --hf-home, or opt out with --skip-sentiment")
            checks["sentiment"] = {
                "status": "failed",
                "error": "missing --hf-home (or --skip-sentiment)",
            }

    if args.intent_bundle is not None:
        _run("intent", lambda: verify_intent_bundle(args.intent_bundle))

    if args.check_spacy:
        _run("spacy", verify_spacy_model)

    if args.check_prompts:
        _run("prompts", lambda: verify_prompts(args.prompts_dir))

    if args.check_offline_tldextract:
        _run("tldextract", verify_offline_tldextract)

    if args.check_privacy_env:
        _run("privacy_env", verify_privacy_env)

    report = {"ok": not errors, "checks": checks, "errors": errors}
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        for name, result in checks.items():
            status = result["status"].upper()
            detail = f" ({result['error']})" if "error" in result else ""
            print(f"[{status}] {name}{detail}")

    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
