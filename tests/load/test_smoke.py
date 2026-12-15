"""Isolate Locust's gevent patches and the server's event loop from pytest."""

import csv
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener

import pytest


@pytest.mark.integration
def test_headless(tmp_path: Path, unused_tcp_port: int) -> None:
    locust = shutil.which("locust")
    if locust is None:
        pytest.skip("install the loadtest group")
    host = f"http://127.0.0.1:{unused_tcp_port}"
    http = build_opener(ProxyHandler({}))
    with subprocess.Popen(
        [sys.executable, "-m", "loadtest.server", "--port", str(unused_tcp_port)],
        stdout=subprocess.PIPE,
    ) as server:
        try:
            for _ in range(300):
                assert server.poll() is None
                try:
                    with http.open(host + "/readyz", timeout=1) as response:
                        assert response.status == 200
                    break
                except URLError:
                    time.sleep(0.1)
            else:
                pytest.fail("stub startup timed out")
            subprocess.run(
                [
                    locust,
                    "-f",
                    "loadtest/locustfile.py",
                    "--headless",
                    "-H",
                    host,
                    "-u",
                    "7",
                    "-r",
                    "7",
                    "-t",
                    "5s",
                    "--csv",
                    str(tmp_path / "run"),
                    "Chat",
                    "Burst",
                    "Invalid",
                    "Probe",
                ],
                check=True,
                timeout=30,
            )
            with (tmp_path / "run_stats.csv").open() as stats:
                rows = list(csv.DictReader(stats))
            assert {r["Name"] for r in rows if int(r["Request Count"])} == {
                "Chat",
                "Burst",
                "expect 413",
                "expect 422",
                "/readyz",
                "/metrics",
                "Aggregated",
            }
            assert all(int(r["Failure Count"]) == 0 for r in rows)
            with http.open(host + "/metrics", timeout=2) as response:
                metrics = response.read()
            for status in ("200", "413", "422"):
                assert f'route="/v1/conversations",status="{status}"'.encode() in metrics
            assert b'convintel_pipeline_latency_seconds_count{channel="chat"}' in metrics
            assert b"convintel_llm_cost_usd_total{" not in metrics
        finally:
            server.send_signal(signal.SIGINT)
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
                raise
        assert server.stdout and b"timer lag" in server.stdout.read()
