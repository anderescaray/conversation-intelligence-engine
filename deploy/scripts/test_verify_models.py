"""Unit tests for `deploy/scripts/verify_models.py` (no network, no model weights needed)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from convintel.operators.intent.bundle import IntentBundleMeta, write_bundle_meta
from convintel.operators.sentiment.model import (
    DEFAULT_MODEL_ID as SENTIMENT_MODEL_ID,
)
from convintel.operators.sentiment.model import (
    PINNED_MODELS as SENTIMENT_PINNED_MODELS,
)
from convintel.transcription.whisper import PINNED_MODELS as WHISPER_PINNED_MODELS


def _load_verifier() -> ModuleType:
    script = Path(__file__).with_name("verify_models.py")
    spec = importlib.util.spec_from_file_location("deploy_verify_models", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


vm = _load_verifier()


def _populate_whisper_dir(target: Path, model_bytes: bytes = b"fake-whisper-weights") -> str:
    target.mkdir(parents=True, exist_ok=True)
    for name in WHISPER_PINNED_MODELS["small"].files:
        payload = model_bytes if name == "model.bin" else f"content-{name}".encode()
        (target / name).write_bytes(payload)
    return hashlib.sha256(model_bytes).hexdigest()


_SCRIPT_PATH = Path(__file__).with_name("verify_models.py")


def _clean_offline_env() -> dict[str, str]:
    env = dict(os.environ)
    env["TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS"] = ""
    env["TLDEXTRACT_CACHE"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["OPENINFERENCE_HIDE_INPUTS"] = "true"
    env["OPENINFERENCE_HIDE_OUTPUTS"] = "true"
    return env


def test_verify_whisper_dir_succeeds_with_matching_sha256(tmp_path: Path) -> None:
    model_dir = tmp_path / "whisper-small"
    digest = _populate_whisper_dir(model_dir)

    result = vm.verify_whisper_dir(model_dir, expected_sha256={"model.bin": digest})

    assert result["status"] == "ok"
    assert result["sha256"]["model.bin"] == digest
    assert set(result["files_checked"]) == set(WHISPER_PINNED_MODELS["small"].files)


def test_verify_whisper_dir_rejects_corrupted_model_bin(tmp_path: Path) -> None:
    model_dir = tmp_path / "whisper-small"
    _populate_whisper_dir(model_dir, b"corrupted")

    with pytest.raises(vm.VerificationError, match="sha256 mismatch"):
        vm.verify_whisper_dir(model_dir)


def test_verify_whisper_dir_rejects_missing_file(tmp_path: Path) -> None:
    model_dir = tmp_path / "whisper-small"
    digest = _populate_whisper_dir(model_dir)
    (model_dir / "tokenizer.json").unlink()

    with pytest.raises(vm.VerificationError, match="missing required file"):
        vm.verify_whisper_dir(model_dir, expected_sha256={"model.bin": digest})


def test_verify_whisper_dir_rejects_unexpected_shadow_file(tmp_path: Path) -> None:
    model_dir = tmp_path / "whisper-small"
    digest = _populate_whisper_dir(model_dir)
    (model_dir / "preprocessor_config.json").write_text("{}", encoding="utf-8")

    with pytest.raises(vm.VerificationError, match="unexpected files"):
        vm.verify_whisper_dir(model_dir, expected_sha256={"model.bin": digest})


def test_verify_whisper_dir_rejects_symlink_escape(tmp_path: Path) -> None:
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")
    model_dir = tmp_path / "whisper-small"
    digest = _populate_whisper_dir(model_dir)
    (model_dir / "config.json").unlink()
    (model_dir / "config.json").symlink_to(outside)

    with pytest.raises(vm.VerificationError, match="outside allowed directories"):
        vm.verify_whisper_dir(model_dir, expected_sha256={"model.bin": digest})


def test_verify_whisper_dir_rejects_broken_symlink(tmp_path: Path) -> None:
    model_dir = tmp_path / "whisper-small"
    digest = _populate_whisper_dir(model_dir)
    (model_dir / "config.json").unlink()
    (model_dir / "config.json").symlink_to(model_dir / "does-not-exist.json")

    with pytest.raises(vm.VerificationError, match="broken symlink"):
        vm.verify_whisper_dir(model_dir, expected_sha256={"model.bin": digest})


def test_verify_whisper_hf_cache_allows_blob_symlinks_and_blocks_refs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pin = WHISPER_PINNED_MODELS["small"]
    repo_root = tmp_path / "hub" / f"models--{pin.repo_id.replace('/', '--')}"
    blobs = repo_root / "blobs"
    refs = repo_root / "refs"
    snap = repo_root / "snapshots" / pin.revision
    blobs.mkdir(parents=True)
    refs.mkdir(parents=True)
    snap.mkdir(parents=True)

    payload = b"pinned-whisper-blob"
    digest = hashlib.sha256(payload).hexdigest()
    monkeypatch.setattr(vm, "WHISPER_PINNED_SHA256", {"small": {"model.bin": digest}})

    for name in pin.files:
        blob = blobs / f"blob-{name}"
        blob.write_bytes(payload if name == "model.bin" else b"meta")
        (snap / name).symlink_to(Path("..", "..", "blobs", blob.name))

    result = vm.verify_whisper_hf_cache(tmp_path)
    assert result["status"] == "ok"
    assert result["sha256"]["model.bin"] == digest

    # Symlink pointing into refs/ (outside blobs/ and snapshot/) must be rejected.
    ref_file = refs / "main"
    ref_file.write_text(pin.revision, encoding="utf-8")
    (snap / "config.json").unlink()
    (snap / "config.json").symlink_to(Path("..", "..", "refs", "main"))
    with pytest.raises(vm.VerificationError, match="outside allowed directories"):
        vm.verify_whisper_hf_cache(tmp_path)


def test_verify_sentiment_hf_cache_checks_manifest_and_blocks_shadow_safetensors(
    tmp_path: Path,
) -> None:
    pin = SENTIMENT_PINNED_MODELS[SENTIMENT_MODEL_ID]
    snap = (
        tmp_path
        / "hub"
        / f"models--{SENTIMENT_MODEL_ID.replace('/', '--')}"
        / "snapshots"
        / pin.revision
    )
    snap.mkdir(parents=True)
    weights = b"sentiment-weights"
    for name in pin.files:
        (snap / name).write_bytes(weights if name == "pytorch_model.bin" else b"meta")

    digest = hashlib.sha256(weights).hexdigest()
    result = vm.verify_sentiment_hf_cache(tmp_path, expected_sha256={"pytorch_model.bin": digest})
    assert result["status"] == "ok"
    assert result["sha256"]["pytorch_model.bin"] == digest

    # Shadowing model.safetensors next to pytorch_model.bin must be rejected.
    (snap / "model.safetensors").write_bytes(b"shadow")
    with pytest.raises(vm.VerificationError, match="unexpected files"):
        vm.verify_sentiment_hf_cache(tmp_path)


def test_verify_sentiment_hf_cache_rejects_empty_file(tmp_path: Path) -> None:
    pin = SENTIMENT_PINNED_MODELS[SENTIMENT_MODEL_ID]
    snap = (
        tmp_path
        / "hub"
        / f"models--{SENTIMENT_MODEL_ID.replace('/', '--')}"
        / "snapshots"
        / pin.revision
    )
    snap.mkdir(parents=True)
    for name in pin.files:
        (snap / name).write_bytes(b"" if name == "pytorch_model.bin" else b"ok")

    with pytest.raises(vm.VerificationError, match="empty"):
        vm.verify_sentiment_hf_cache(tmp_path)


def test_verify_intent_bundle_validates_meta_and_label_order(tmp_path: Path) -> None:
    bundle = tmp_path / "intent-bundle"
    bundle.mkdir()
    meta = IntentBundleMeta(
        labels=("card_arrival", "lost_or_stolen_card"),
        temperature=1.15,
        threshold=0.82,
        max_length=128,
        base_model="distilbert-base-uncased",
        dataset_version="mteb/banking77@18072d2",
    )
    write_bundle_meta(bundle, meta)
    (bundle / "config.json").write_text(
        json.dumps(
            {
                "num_labels": 2,
                "id2label": {"0": "card_arrival", "1": "lost_or_stolen_card"},
            }
        ),
        encoding="utf-8",
    )
    (bundle / "model.safetensors").write_bytes(b"weights")
    (bundle / "tokenizer.json").write_text("{}", encoding="utf-8")

    result = vm.verify_intent_bundle(bundle)
    assert result["status"] == "ok"
    assert result["num_labels"] == 2
    assert result["weight_files"] == ["model.safetensors"]


def test_verify_intent_bundle_rejects_empty_config_and_swapped_labels(tmp_path: Path) -> None:
    bundle = tmp_path / "intent-bundle"
    bundle.mkdir()
    meta = IntentBundleMeta(
        labels=("a", "b"),
        temperature=1.0,
        threshold=0.8,
        max_length=128,
        base_model="distilbert-base-uncased",
        dataset_version="test",
    )
    write_bundle_meta(bundle, meta)
    (bundle / "model.safetensors").write_bytes(b"weights")
    (bundle / "tokenizer.json").write_text("{}", encoding="utf-8")

    # Empty config.json must fail (never silently skipped).
    (bundle / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(vm.VerificationError, match="must declare"):
        vm.verify_intent_bundle(bundle)

    # Swapped label order must fail.
    (bundle / "config.json").write_text(
        json.dumps({"num_labels": 2, "id2label": {"0": "b", "1": "a"}}),
        encoding="utf-8",
    )
    with pytest.raises(vm.VerificationError, match="label order mismatch"):
        vm.verify_intent_bundle(bundle)

    # Non-object config.json must raise VerificationError (not AttributeError).
    (bundle / "config.json").write_text("[]", encoding="utf-8")
    with pytest.raises(vm.VerificationError, match="JSON object"):
        vm.verify_intent_bundle(bundle)


def test_verify_intent_bundle_rejects_tokenizer_config_without_vocab(tmp_path: Path) -> None:
    bundle = tmp_path / "intent-bundle"
    bundle.mkdir()
    meta = IntentBundleMeta(
        labels=("a", "b"),
        temperature=1.0,
        threshold=0.8,
        max_length=128,
        base_model="distilbert-base-uncased",
        dataset_version="test",
    )
    write_bundle_meta(bundle, meta)
    (bundle / "config.json").write_text(json.dumps({"num_labels": 2}), encoding="utf-8")
    (bundle / "model.safetensors").write_bytes(b"weights")
    (bundle / "tokenizer_config.json").write_text("{}", encoding="utf-8")

    with pytest.raises(vm.VerificationError, match="missing tokenizer vocab"):
        vm.verify_intent_bundle(bundle)


def test_verify_prompts_loads_repo_prompts() -> None:
    result = vm.verify_prompts()
    assert result["status"] == "ok"
    assert result["prompts"] == ["summary/v1", "intent_verifier/v1"]


def test_verify_offline_tldextract_requires_both_env_vars(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS", raising=False)
    monkeypatch.setenv("TLDEXTRACT_CACHE", "")
    with pytest.raises(vm.VerificationError, match="TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS"):
        vm.verify_offline_tldextract()

    monkeypatch.setenv("TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS", "")
    monkeypatch.delenv("TLDEXTRACT_CACHE", raising=False)
    with pytest.raises(vm.VerificationError, match="TLDEXTRACT_CACHE"):
        vm.verify_offline_tldextract()


def test_verify_offline_tldextract_passes_in_fresh_process() -> None:
    # Run in a fresh Python process because `tldextract.TLDExtract.__init__` evaluates
    # `get_cache_dir()` at module import time (mirroring real container startup with ENV vars).
    proc = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT_PATH),
            "--skip-whisper",
            "--skip-sentiment",
            "--check-offline-tldextract",
            "--json",
        ],
        env=_clean_offline_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["checks"]["tldextract"]["disk_cache_enabled"] is False
    assert payload["checks"]["tldextract"]["sample_fqdn"] == "example.co.uk"


def test_verify_privacy_env_catches_openinference_numeric_one_trap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    # F13: "1" silently falls back to False in openinference-instrumentation!
    monkeypatch.setenv("OPENINFERENCE_HIDE_INPUTS", "1")
    monkeypatch.setenv("OPENINFERENCE_HIDE_OUTPUTS", "1")
    with pytest.raises(vm.VerificationError, match="not hiding LLM payloads"):
        vm.verify_privacy_env()

    monkeypatch.setenv("OPENINFERENCE_HIDE_INPUTS", "true")
    monkeypatch.setenv("OPENINFERENCE_HIDE_OUTPUTS", "true")
    result = vm.verify_privacy_env()
    assert result["status"] == "ok"
    assert result["openinference_hide_inputs"] is True
    assert result["openinference_hide_outputs"] is True


def test_cli_fails_closed_without_model_args_or_explicit_skips(
    capsys: pytest.CaptureFixture[str],
) -> None:
    code = vm.main(["--check-prompts", "--json"])
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["checks"]["whisper"]["status"] == "failed"
    assert payload["checks"]["sentiment"]["status"] == "failed"


def test_cli_json_exit_code_zero_with_explicit_skips() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            str(_SCRIPT_PATH),
            "--skip-whisper",
            "--skip-sentiment",
            "--check-prompts",
            "--check-offline-tldextract",
            "--check-privacy-env",
            "--json",
        ],
        env=_clean_offline_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["ok"] is True
    assert payload["checks"]["prompts"]["status"] == "ok"
    assert payload["checks"]["tldextract"]["status"] == "ok"
    assert payload["checks"]["privacy_env"]["status"] == "ok"
