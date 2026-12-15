# Local load and event-loop experiment

From the repository root, start a fresh server in one terminal for each run.
Wait for startup, run one profile in another terminal and press Ctrl+C on the
server immediately afterward to print timer lag. Add `--inline` to the server
command for the blocking control. Keep the port free and use synthetic data only.

```sh
uv run --group loadtest python -m loadtest.server

uv run --group loadtest locust -f loadtest/locustfile.py --headless -t 18s -u 9 -r 4 Chat Probe
uv run --group loadtest locust -f loadtest/locustfile.py --headless -t 18s -u 25 -r 25 Burst Probe
uv run --group loadtest locust -f loadtest/locustfile.py --headless -t 18s -u 4 -r 4 Invalid Probe
```

One user polls readiness and metrics every 100 ms plus response time. Chat
users wait 200–600 ms between 4, 8 or 20-turn conversations. Burst starts
24 chat users together with no think time. Invalid pairs malformed schema
with a 1 MiB + 1 byte body and requires exactly 422 and 413 respectively.

Locust accepts only IPv4 loopback, disables redirects and posts to a stub-only
path. The launcher maps that path to the real capped API route. It uses a
temporary spool and the real LangGraph pipeline with four synthetic operators.
The summary waits 100 ms asynchronously. There is no provider client or
verifier call. The [task brief](../docs/tasks/T15-load-tests.md) documents a
separate opt-in billable smoke and the [monitoring guide](../infra/prometheus/README.md)
explains the production scrape target. Run the free regression with
`uv run --group loadtest pytest -m integration tests/load`.

## Local results, 2026-12-15

Ryzen 9 8940HX, 32 logical CPUs, Python 3.12, one Uvicorn process and
Locust 2.48 on the same host. Each cell shows p50 / p95 / p99 in milliseconds.
Locust rounds HTTP percentiles. Lag measures excess time over a 10 ms asyncio
sleep from startup through shutdown. Short runs include ramp-up and host noise.

| Workload | POST count | POST | Ready | Metrics | Loop lag |
|---|---:|---|---|---|---|
| Steady | 270 | 112 / 120 / 120 | 2 / 2 / 3 | 2 / 2 / 3 | 0.9 / 1.6 / 2.3 |
| Burst, worker | 3,206 | 120 / 200 / 240 | 2 / 37 / 100 | 2 / 6 / 17 | 0.6 / 2.8 / 12.5 |
| Burst, inline | 1,255 | 330 / 500 / 560 | 58 / 170 / 210 | 17 / 60 / 148 | 24.7 / 93.1 / 169.4 |
| Oversize 413 | 140 | 1 / 2 / 2 | 2 / 2 / 4 | 1 / 2 / 2 | 0.8 / 1.2 / 2.2 |
| Invalid 422 (same run) | 140 | 2 / 4 / 9 | shared | shared | shared |

All 6,197 recorded requests including probes met their response checks.
Inline CPU work blocked the event loop. Moving the same 50,000 PBKDF2-SHA256
iterations to asyncio.to_thread reduced burst p95 lag from 93.1 to 2.8 ms.
The worker run still saw a 118 ms maximum stall and 100 ms readiness p99.
Probe delays alone cannot distinguish event-loop stalls from dependency or
thread scheduling. The fixed summary wait dominates steady latency.

Keep CPU inference off the loop, as the production PII, intent and sentiment
operators already do. Measure their queue times and PII lock contention with
cached models before choosing worker counts. These simulated runs establish
neither model throughput nor production SLO compliance. They cover no ASR,
real model inference, provider pricing or external tracing.
