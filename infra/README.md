# Local observability stack

Everything runs via `docker compose` from this directory (or with `-f` from the repo root).
All credentials below are **local-only** — nothing here is deployed anywhere.

```bash
docker compose -f infra/docker-compose.yml up -d     # start everything
docker compose -f infra/docker-compose.yml ps        # check health
docker compose -f infra/docker-compose.yml down      # stop (add -v to wipe data)
```

## Services

| Service    | URL / port                          | Credentials (local only)                    |
|------------|-------------------------------------|---------------------------------------------|
| Phoenix    | http://localhost:6006 (UI + OTLP/HTTP) | —                                        |
| Phoenix    | `localhost:4317` (OTLP/gRPC)         | —                                           |
| Prometheus | http://localhost:9090                | —                                           |
| Grafana    | http://localhost:3000                | `admin` / `admin`                           |
| MLflow     | http://localhost:5000                | —                                           |
| Postgres   | `localhost:5432`                     | `convintel` / `convintel`, DBs `convintel` + `mlflow` |

## How the pieces connect

- **Phoenix** receives traces over OTLP/HTTP at `http://localhost:6006/v1/traces`
  (`PHOENIX_COLLECTOR_ENDPOINT` in `.env`). `convintel.telemetry.setup()` points there.
- **Prometheus** scrapes:
  - itself (`localhost:9090`),
  - `host.docker.internal:8000` — the FastAPI service (`/metrics`, T12),
  - `host.docker.internal:9100` — the demo script below.
- **Grafana** is provisioned as code: the Prometheus datasource lives in
  `grafana/provisioning/datasources/` and dashboards (e.g. *Pipeline overview*) in
  `grafana/dashboards/`. Changes to those files are picked up within ~10 s.
- **MLflow** uses Postgres (`mlflow` database) as backend store and a named volume
  (`mlflow-artifacts`) as artifact root. Track with `MLFLOW_TRACKING_URI=http://localhost:5000`.

## Demo: trace in Phoenix + metrics in Grafana

With the stack healthy, run on the host:

```bash
uv run python -m convintel.telemetry.demo
```

It emits a synthetic `conversation.process` trace (child spans `operator.*` and
`llm.call`) every 10 s and serves metrics on `:9100` for Prometheus to scrape.
Then:

- Phoenix → project `convintel` → see the trace tree.
- Grafana → *Pipeline overview* → latency p50/p95, error rate, verifier rate.
- Prometheus → query e.g. `convintel_operator_latency_seconds_count`.

Ctrl+C stops the demo; the stack keeps running.

## LLM payloads in traces

By default traces carry **no** conversation text, prompts, summaries, verifier reasoning or
error messages. `TELEMETRY_HIDE_LLM_PAYLOADS` (`Settings.telemetry_hide_llm_payloads`, default
`true`, local development included) controls it:

| | `true` (default) | `false` |
|---|---|---|
| Span tree, names, timings, status code | yes | yes |
| Model id, provider, token counts, cost, finish reason, prompt version, conversation id | yes | yes |
| `input.value` / `output.value` of LLM calls and LangGraph nodes | `__REDACTED__` | redacted conversation, prompt, answer |
| Messages, tool schemas, invocation parameters, LangChain metadata | dropped | yes |
| Errors on LangChain/LangGraph spans | exception type only | type, message and traceback |
| Errors on our own spans | exception type at most | exception type at most |

To read prompts and answers in your local Phoenix, set it to `false` and restart the app:

```bash
TELEMETRY_HIDE_LLM_PAYLOADS=false
```

Spans then carry the conversation **after** PII redaction (it runs before the graph), so never
raw PII that the redactor detected, but still customer text: do not use it with a shared or
deployed Phoenix. The setting affects new spans only; what Phoenix already stored stays there.

OpenInference's own `OPENINFERENCE_HIDE_*` variables have **no effect** on this app, in either
direction: `convintel.telemetry.setup()` passes an explicit `TraceConfig`. They would also not be
enough: they cover neither exception events nor status descriptions, and they read any value
other than `true`/`false` (`1` included) as "do not hide". What `TraceConfig` cannot mask is
removed by `PayloadFreeExporter` just before export, with an allowlist for OpenInference
attributes; it also masks `input.value` and `output.value` itself. A span processor added to the
provider with another exporter bypasses that second step: wrap its exporter in
`convintel.telemetry.PayloadFreeExporter` too.

## Data persistence

Named volumes (`postgres-data`, `phoenix-data`, `grafana-data`,
`mlflow-artifacts`) survive `down`. Use `down -v` to reset everything.
