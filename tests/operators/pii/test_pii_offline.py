"""Redacting an email must not reach the network (#47).

Presidio's `EmailRecognizer` validates every match with `tldextract.extract()`, whose default
extractor downloads the Public Suffix List on first use, per cache directory. These tests start
from tldextract's defaults with an empty cache, as on a fresh deploy, and refuse every socket.
"""

import asyncio
import json
import os
import socket
import ssl
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import tldextract
import tldextract.tldextract
from pii_synthetic_cases import make_conversation
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.predefined_recognizers import EmailRecognizer

from convintel.operators.pii import PIIRedactor, build_analyzer, recognizers
from convintel.operators.pii.recognizers import OfflineEmailRecognizer

EMAIL = "marisol.q@example.com"

_COLD_START = """
import json, socket, ssl, sys
attempts = []
def refuse(*args, **kwargs):
    attempts.append("getaddrinfo"); raise OSError("network disabled by test")
socket.getaddrinfo = refuse
for cls in (socket.socket, ssl.SSLSocket):
    for name in ("connect", "connect_ex", "send", "sendall", "recv", "recv_into"):
        original = getattr(cls, name)
        def guarded(self, *args, _original=original, _name=name, **kwargs):
            if self.family in (socket.AF_INET, socket.AF_INET6):
                attempts.append(_name); raise OSError("network disabled by test")
            return _original(self, *args, **kwargs)
        setattr(cls, name, guarded)
from convintel.operators.pii.recognizers import OfflineEmailRecognizer, load_bundled_psl
load_bundled_psl()
valid = OfflineEmailRecognizer().validate_result("t.wrenfield@example.co.uk")
json.dump({"attempts": attempts, "valid": valid}, sys.stdout)
"""
"""Runs in a new process: the module-level extractor loads its list here, under the guard."""


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[str]]:
    """Refuse and record every DNS lookup, and every connect, send or receive on an IP socket.

    Same guard as the sentiment integration test: local sockets (asyncio's self-pipe) pass.
    """
    attempts: list[str] = []

    def refuse_lookup(*args: Any, **kwargs: Any) -> Any:
        attempts.append(f"getaddrinfo {args[0] if args else ''}")
        raise OSError("network disabled by test")

    def guard(cls: type[socket.socket], method: str) -> None:
        original = getattr(cls, method)

        def guarded(self: socket.socket, *args: Any, **kwargs: Any) -> Any:
            if self.family in (socket.AF_INET, socket.AF_INET6):
                attempts.append(f"{cls.__name__}.{method}")
                raise OSError("network disabled by test")
            return original(self, *args, **kwargs)

        monkeypatch.setattr(cls, method, guarded)

    monkeypatch.setattr(socket, "getaddrinfo", refuse_lookup)
    io = ("connect", "connect_ex", "send", "sendall", "recv", "recv_into")
    for method in io:
        guard(socket.socket, method)
    for method in (*io, "read", "write"):
        guard(ssl.SSLSocket, method)
    yield attempts


@pytest.fixture
def fresh_tldextract(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """tldextract exactly as shipped (default URLs, snapshot fallback) with an empty disk cache."""
    cache = tmp_path / "tldextract-cache"
    monkeypatch.setattr(tldextract, "extract", tldextract.tldextract.extract)
    monkeypatch.setattr(
        tldextract.tldextract, "TLD_EXTRACTOR", tldextract.TLDExtract(cache_dir=str(cache))
    )
    return cache


async def test_redacting_an_email_opens_no_network_connection(
    redactor: PIIRedactor, no_network: list[str], fresh_tldextract: Path
) -> None:
    conversation = make_conversation(f"Please write to {EMAIL} about my order.")

    result = await redactor.run(conversation)

    assert no_network == []
    # tldextract's default extractor was never consulted: it would have created its cache.
    assert not await asyncio.to_thread(fresh_tldextract.exists)
    assert [e.entity_type for e in result.output.entities] == ["EMAIL_ADDRESS"]
    text = result.output.redacted_conversation.turns[0].text
    assert text == "Please write to <EMAIL_ADDRESS> about my order."


def test_the_stock_email_recognizer_is_replaced(analyzer: AnalyzerEngine) -> None:
    emails = [
        r
        for r in analyzer.registry.recognizers
        if "EMAIL_ADDRESS" in r.supported_entities or isinstance(r, EmailRecognizer)
    ]
    assert [type(r) for r in emails] == [OfflineEmailRecognizer]


@pytest.mark.parametrize(
    ("address", "valid"),
    [
        ("marisol.q@example.com", True),
        ("t.wrenfield@example.co.uk", True),
        ("tobias+billing@example.org", True),
        ("ops@example.xn--p1ai", True),
        ("ops@example.notarealsuffix", False),
        ("ops@printer.local", False),
    ],
)
def test_validation_uses_the_bundled_public_suffix_list(
    address: str, valid: bool, no_network: list[str]
) -> None:
    assert OfflineEmailRecognizer().validate_result(address) is valid
    assert no_network == []


def test_the_bundled_list_is_loaded_when_the_analyzer_is_built(
    blank_spacy_model: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Parsing the snapshot belongs to startup (`warmup()` builds the analyzer), not a request."""
    loaded: list[str] = []
    real = recognizers._BUNDLED_PSL  # pyright: ignore[reportPrivateUsage]

    def spy(text: str) -> Any:
        loaded.append(text)
        return real(text)

    monkeypatch.setattr(recognizers, "_BUNDLED_PSL", spy)
    build_analyzer(str(blank_spacy_model))
    assert loaded == ["example.com"]


def test_a_cold_process_loads_the_list_without_network_or_disk_cache(tmp_path: Path) -> None:
    """In-process tests share an extractor loaded by earlier fixtures; this one starts cold.

    tldextract reads `TLDEXTRACT_CACHE` when it is imported, so a fresh process is the only way
    to point the default cache at an empty directory and see whether anything is written there.
    """
    cache = tmp_path / "tldextract-cache"
    env = {**os.environ, "TLDEXTRACT_CACHE": str(cache)}
    env.pop("TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS", None)
    done = subprocess.run(
        [sys.executable, "-c", _COLD_START],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=True,
    )
    assert json.loads(done.stdout) == {"attempts": [], "valid": True}
    assert not cache.exists()
