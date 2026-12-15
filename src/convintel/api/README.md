# convintel.api

FastAPI service (T12 part 1, no persistence). In production, `create_production_app()` is the
composition root: it reads `Settings` and builds the real pipeline (T10) when the server starts.
Serve it with uvicorn's `--factory`:

```bash
uv run uvicorn convintel.api.main:create_production_app --factory
```

There is no module-level app: importing `convintel.api` has no side effects. Tests and custom
wiring build the app with `create_app(...)` and inject their own seams:

```python
from convintel.api import create_app

app = create_app(
    pipeline=my_pipeline, fetcher=my_fetcher, public_base_url="https://api.example.com"
)
```

## Endpoints

| Route | Purpose | Responses |
|---|---|---|
| `POST /v1/conversations` | `Conversation` in, `ConversationInsights` out. No turns + `audio_uri` → transcribed first. | 200, 400 invalid `Content-Length`, 413 body or audio too large, 422 audio rejected / invalid body, 5xx |
| `POST /v1/twilio/sms` | Incoming SMS webhook → pipeline. | 200 empty TwiML, 400, 403, 413, 415, 503 |
| `POST /v1/twilio/recording` | Recording status callback → fetcher → spool → transcriber → pipeline. | 204, 400, 403, 413, 415, 422, 503 |
| `GET /healthz` | Liveness. | 200 |
| `GET /readyz` | 200 only after `pipeline.warmup()` succeeded. | 200 / 503 |
| `GET /metrics` | Prometheus text, default registry (`convintel.telemetry` metrics). | 200 |

## Seams (`convintel.api.protocols`)

- `Pipeline`: `async analyze(conversation) -> ConversationInsights`, `async warmup()`.
  Warmup runs in the lifespan, after `telemetry.setup()`; if it raises, startup fails.
  Each failure is logged as `"<operator>:<ErrorType>"` (members of the pipeline's
  `ExceptionGroup` one by one; `PipelineError` uses its stage, e.g.
  `"warmup_timeout:PipelineError"`; anything else by type name), never with its message.
- `RecordingFetcher`: `async fetch(recording, spool_dir) -> Path`. No implementation ships yet,
  so the recording webhook answers 503 to correctly signed requests until one is passed to
  `create_app`. The returned file is deleted after transcription (see spool lifecycle), so
  return a fresh file per call.
- Transcriber: the `Transcriber` contract; defaults to `WhisperTranscriber()`.

## Safety rules enforced here

- **Twilio**: both `TWILIO_AUTH_TOKEN` and a well-formed `TWILIO_ACCOUNT_SID` are required,
  otherwise 503 (fail closed). Signatures are verified by the T01 helper against
  `public_base_url + path` (or the request URL when unset), never forwarded headers. Bodies over
  64 KiB, non-form content types and repeated fields are rejected before verification.
  The signature is checked before anything else that can fail with 503: the pipeline and the
  recording fetcher are looked up only after it passes, so an unsigned request gets 403 and
  learns nothing about what is configured. The Twilio credentials are the one exception (no
  signature can be verified without them). Between the two, the signed payload is validated in
  full (normalization, then `RecordingDuration`), so once the credentials are set a malformed
  payload is a 400 and a too-long recording a 413 whatever else is configured; only a valid
  request can get the 503 for a missing pipeline or fetcher. Order per
  request: credentials (503) → content type, size, form (415, 413, 400) → signature (403) →
  payload (400) → declared duration (413) → pipeline and fetcher (503).
- **Audio** (`AudioSpool`): `audio_uri` must resolve (symlinks followed) to a regular file inside
  the spool directory, at most 128 MiB and 3600 s by its container header. Twilio recordings are
  also rejected by `RecordingDuration` before any download; a non-finite or negative
  `RecordingDuration` is a 400 from the ingest normalizer. A non-finite (NaN, ±inf) or negative
  duration from the container header is rejected by `AudioSpool.check_duration` as
  `invalid_duration` (422) before the limit check, since NaN compares false against any limit.
  The header probe runs on every `audio_uri` of `POST /v1/conversations` (with or without
  turns) and on every recording `POST /v1/twilio/recording` downloads. Confinement is checked
  before existence, so rejections do not reveal files outside the spool.
- **Spool lifecycle**: recordings the API fetched (Twilio) are deleted when transcription ends,
  on success or failure (`recordings.fetched_recording`); Twilio keeps the original and retries,
  so a retry refetches. Files clients placed for `POST /v1/conversations` are never deleted by
  request handling. At startup the lifespan runs `sweep_spool`, which removes regular files
  older than `AUDIO_SPOOL_TTL_S` (24 h) anywhere in the spool, client files included: it is the
  retention bound for raw audio. Deletion never follows symlinks, never deletes them and never
  leaves the spool.
- **Spool trust model**: the spool directory must be writable only by the API process (and by
  whatever the operator uses to place client audio, under the same trust). Confinement is
  checked on the resolved path and the file is opened afterwards; a writer able to swap a file
  for a symlink between those two steps could redirect the read. That race is not defended in
  code: the deployment (T13) must keep the spool private to the API.
- **Pipeline input after a Twilio recording**: the fetched file is deleted as soon as
  transcription ends, so the conversation handed to the pipeline has `audio_uri=None`; the
  pipeline must work from `turns` alone. For `POST /v1/conversations` the client's `audio_uri`
  is kept (the API does not delete client files).
- **Body size**: `POST /v1/conversations` bodies over `MAX_CONVERSATION_BYTES` (1 MiB) get 413
  `Request body too large.` before any JSON parsing (declared `Content-Length` or streamed bytes).
  A `Content-Length` header that is present but not only ASCII digits (empty, signs, spaces,
  `"²"` and other non-ASCII digits), or sent more than once, gets 400
  `Invalid Content-Length header.` on every route that reads a capped body; a header with no
  value is not treated as absent. A streamed body is checked before each chunk is copied, so
  the buffer never exceeds the cap. On rejection the chunk that crosses it is already in memory
  (the server read it), so the peak is the cap plus that chunk, and nothing after it is read;
  uvicorn's flow control bounds the chunk size, another ASGI server may not. An accepted body
  is copied once more to `bytes`, so its peak is about twice its size.
- **Redaction cannot be skipped from outside**: every conversation reaches the pipeline with
  `redacted=False`, whatever the client, Twilio payload or transcriber set. The pipeline (T10)
  must still redact unconditionally and not branch on the flag; this API guard is only the
  first line.
- **No conversation text out of band**: error bodies are fixed strings (validation errors return
  only `loc` and `type`), logs carry exception type names only, spans `api.*` carry
  `conversation.id`, `channel` and `error.type`.

## Span status

`api.*` spans are INTERNAL spans, but they are the only per-request spans (no SERVER span is
created), so they apply the OTel HTTP server rule: a failure answered with a 4xx (an
`HTTPException` below 500, or `AudioRejectedError`) is the caller's mistake and leaves the span
status unset, without `error.type`. Anything else (5xx, unexpected exceptions) sets the status to
ERROR and `error.type` to the exception's type name, never its message. One exception: on
`POST /v1/twilio/recording`, an `AudioRejectedError` for the file our own fetcher downloaded
still answers 413/422, but marks the span ERROR, since the fault is not the caller's.

## Error mapping

| Exception | Status | Body `detail` |
|---|---|---|
| `AudioRejectedError` | 413 (`too_large`, `too_long`), 422 (other reasons) | Audio rejected. (plus `reason`, a fixed code) |
| `ServiceNotConfiguredError` | 503 | Service not configured. |
| `TranscriptionError` | 500 | Transcription failed. |
| `LLMError` | 502 | An upstream model call failed. |
| `OperatorError` | 500 | Conversation analysis failed. |
| other `ConvIntelError` | 500 | The request could not be processed. |
| any other exception | 500 | Internal server error. |

## Metrics

`convintel_requests_total{route, status}` counts every request except probes (`/healthz`,
`/readyz`, `/metrics`), so the 5xx ratio matches the error-rate SLO. `route` is the route
template; unknown paths share `route="unmatched"`. An exception raised after the response
headers were sent (e.g. inside a streaming body) is counted as `status="500"`, whatever status
was already sent, and re-raised so the server aborts the response; only the exception type is
logged by the API.

## Tests

Unit tests (`tests/api/`, fakes for the pipeline, transcriber and fetcher, sockets blocked) run
with `uv run pytest`.

The end-to-end test, `tests/api/test_production_app_integration.py`, serves
`create_production_app()` with the real `Settings` through a `TestClient` context manager, so
the lifespan runs the real telemetry setup and warmups. It posts one synthetic conversation with
planted fictitious PII to `POST /v1/conversations`, checks the insights, and checks that no
planted value appears in the response body. It needs:

- the stack up: `docker compose -f infra/docker-compose.yml up -d` (from the main checkout),
  with MLflow serving `intent-classifier@champion` and Phoenix receiving the spans;
- the `ml` group: `uv sync --group ml` (it skips without it);
- `ANTHROPIC_API_KEY` in the environment or `.env` (the summary uses the `Settings` provider
  and model, `claude-haiku-4-5` by default).

```bash
uv run pytest -m integration tests/api/test_production_app_integration.py
```

One run makes one summary call, about $0.002 (it prints the cost from the response).

The lifespan runs the production `telemetry.setup()`, which sets the process-wide tracer
provider (OTLP to Phoenix); OpenTelemetry allows that only once per process, so whichever module
calls `setup()` first owns it. Run the test alone or with `-m integration`, as above, never in
one process with `tests/telemetry/test_setup.py` (e.g. `-m ""`), which would then not see its
own spans. The same constraint applies to `tests/pipeline/test_pipeline_integration.py`, which
attaches its in-memory exporter to whichever provider is already installed.

The lifespan sweeps the app's spool at startup and deletes files older than 24 h; the production
default, `var/spool/audio` under the working directory, may hold real audio. The test points the
app at a spool under `tmp_path` (`isolate_spool` in `tests/api/api_support.py`) before the
lifespan runs, and a unit test proves the sweep stays there. The long-term fix is a human-owned
spool path setting that `create_production_app()` passes to `create_app` (#27).
