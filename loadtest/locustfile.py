"""Only the stub serves this prefix. Never follow redirects to another API."""

import random
import re
from uuid import uuid4

from locust import HttpUser, between, constant, task

CHAT = "/_loadtest/v1/conversations"
DIALOGUE = (
    "My new card has not arrived.",
    "When did you place the order?",
    "More than two weeks ago. Can I track it?",
    "I can check the delivery estimate.",
)


class Local(HttpUser):
    abstract = True
    host = "http://127.0.0.1:18080"

    def on_start(self) -> None:
        if not re.fullmatch(r"http://127\.0\.0\.1:[0-9]+", str(self.client.base_url)):
            raise ValueError("Only a local stub is supported")
        self.client.trust_env = False


class Chat(Local):
    wait_time = between(0.2, 0.6)

    @task
    def chat(self) -> None:
        cid = uuid4().hex
        turns = [
            {"index": i, "speaker": "agent" if i % 2 else "customer", "text": text}
            for i, text in enumerate(DIALOGUE * random.choice((1, 1, 2, 5)))
        ]
        body = {"id": cid, "channel": "chat", "started_at": "2026-01-01T10:00:00Z", "turns": turns}
        with self.client.post(
            CHAT,
            json=body,
            name=type(self).__name__,
            catch_response=True,
            timeout=10,
            allow_redirects=False,
        ) as response:
            if response.status_code != 200:
                response.failure(f"chat HTTP {response.status_code}")
            else:
                try:
                    result = response.json()
                except ValueError:
                    response.failure("malformed chat response")
                    return
                if (
                    not isinstance(result, dict)
                    or result.get("pipeline_version") != "loadtest"
                    or result.get("conversation_id") != cid
                    or result.get("errors") != []
                ):
                    response.failure("wrong or degraded result")


class Burst(Chat):
    wait_time = constant(0)


class Invalid(Local):
    wait_time = between(0.25, 0.5)

    @task
    def rejected(self) -> None:
        for code, data in [(422, b"{}"), (413, b"x" * (1024 * 1024 + 1))]:
            with self.client.post(
                CHAT,
                data=data,
                headers={"Content-Type": "application/json"},
                name=f"expect {code}",
                catch_response=True,
                timeout=10,
                allow_redirects=False,
            ) as r:
                if r.status_code == code:
                    r.success()
                else:
                    r.failure(f"expected {code}, got {r.status_code}")


class Probe(Local):
    fixed_count = 1
    wait_time = constant(0.1)

    @task
    def probes(self) -> None:
        for path, marker in [("/readyz", b'"ready"'), ("/metrics", b"convintel_requests_total")]:
            with self.client.get(path, catch_response=True, timeout=5, allow_redirects=False) as r:
                if r.status_code != 200 or marker not in r.content:
                    r.failure(f"bad {path}")
