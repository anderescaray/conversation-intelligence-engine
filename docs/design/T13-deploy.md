# T13 — Design proposal: Cloud Run deployment, offline container images, and production hardening

**Status:** proposal for review (not an ADR; ADRs are numbered and created by the human).
**Branch context:** `docs/T13-deploy-design` at `0f7cbb0` (`origin/main`, includes PR #63 Whisper pin; T12 part 2 is still in design at `origin/docs/T12-part2-design`). No code in `src/`, `tests/`, `pyproject.toml`, `uv.lock`, `contracts/`, or `config.py` was modified; nothing has been deployed to a cloud account.

**Inputs read:** `AGENTS.md`, `docs/ARCHITECTURE.md`, `docs/PLAN.md`, `docs/adr/0005-pytorch-cu128-dependency-group.md`, `docs/design/T12-part2.md` (`origin/docs/T12-part2-design`), `pyproject.toml`, `uv.lock`, `.env.example`, `.github/workflows/ci.yml`, `infra/docker-compose.yml`, `infra/README.md`, `src/convintel/` (all runtime modules), `tests/pipeline/test_pipeline_integration.py`, GitHub issues #17, #20, #23, #31, #46, #47, #54, #64, #65, and PRs #45 and #63.

**Sources** are cited inline as `[n]` (list at the end). Anything not backed by a citation or local empirical check is marked **(assumption)** and should be verified before the PR that depends on it.

---

## 0. Facts that shape the design

| # | Fact | Source |
|---|---|---|
| F1 | Cloud Run startup probe budget is `failureThreshold × periodSeconds`, capped at **600 s** on CPU instances and **1800 s** on GPU instances. `timeoutSeconds` cannot exceed `periodSeconds`. Default TCP probe is 240 s (`periodSeconds=240, timeoutSeconds=240, failureThreshold=1`). Liveness probes stay disabled until the startup probe succeeds. | [1] |
| F2 | Cloud Run **Startup CPU Boost** temporarily doubles CPU during startup (1→2, 2→4, 4→8 vCPU; 6/8→8 vCPU) and bills the boost only during startup plus 10 s after completion. | [2] |
| F3 | Cloud Run **NVIDIA L4 GPU** (24 GiB VRAM, driver 580.x / CUDA 13.0) allows 1 full GPU per instance (no fractional L4), requires **≥ 4 vCPU and ≥ 16 GiB RAM**, requires **instance-based billing** (billed for the full container lifecycle, though still scales to zero when idle), and is available in `us-central1`, `us-east4`, `europe-west1`, `europe-west4`, `asia-southeast1` (plus `asia-south1` by invitation). Reference `us-central1` GPU rate: ~$0.0001867/s (~$0.67/h) non-zonal or ~$0.0002909/s (~$1.05/h) zonal, plus vCPU and GiB-second charges. | [3], [4] |
| F4 | Cloud Run **request-based billing** (CPU only) throttles CPU outside active requests; **instance-based billing** keeps CPU allocated for the full instance lifecycle. Idle instances can be shut down at any time. | [5] |
| F5 | Cloud Run has **no strict total container image size limit**; Artifact Registry pulls within the same region incur no cross-region egress charges, and storage is billed per GiB-month. | [6], [7] |
| F6 | Cloud Run's writable filesystem and in-memory (`emptyDir`) volumes live in **container RAM** (tmpfs) and count against the memory limit. An uncapped in-memory volume defaults to half of instance memory; setting an explicit `size_limit` makes writes fail with `ENOSPC` instead of OOM-killing the instance. | [8] |
| F7 | Cloud Run **GCS FUSE** volume mounts read objects over HTTP/TCP with default 32 MiB stat cache + 4 MiB type cache (~1 MiB per active read; ~64 MiB per streaming write), and do not eliminate cold-start weight-read latency unless paired with streaming loaders. | [9] |
| F8 | Cloud Run connects to **Cloud SQL for PostgreSQL** via the built-in Auth Proxy Unix socket at `/cloudsql/<PROJECT>:<REGION>:<INSTANCE>` (encrypted, zero extra Python dependency). Each Cloud Run instance can open up to 100 connections; cap via `db_pool_max_size` and `max_instances`. | [10] |
| F9 | Cloud Run natively binds **Secret Manager** secrets as env vars or mounted files (`secret_key_ref`). Pinning a numeric version binds that revision immutably for rollbacks; `:latest` resolves on each new revision deployment. | [11] |
| F10 | Cloud Run **revisions** are immutable; traffic can be split by percentage across revisions and routed to **revision tags** (`https://<tag>---<service>-<hash>.a.run.app`) for pre-traffic smoke tests. When Terraform scaffolds a service whose image and traffic are updated by CD/T14, `lifecycle { ignore_changes }` on `traffic` and `image` prevents Terraform from reverting canary splits. | [12], [13] |
| F11 | Cloud Run supports Prometheus scraping via the **Managed Service for Prometheus (GMP) sidecar** (a Cloud Run–tuned OTel collector that adds a startup scrape at +10 s and a shutdown scrape; Google recommends instance-based billing to prevent scrape throttling) or an **OTLP collector sidecar**. | [14] |
| F12 | Cloud Run request timeout defaults to 300 s (max 3600 s). Cloud Tasks HTTP target `dispatchDeadline` is capped at **30 min (1800 s)** (`docs/design/T12-part2.md` F7, F8). | [15] |
| F13 | `openinference-instrumentation 0.1.70` `TraceConfig._cast_value` parses `OPENINFERENCE_HIDE_*` env vars accepting **only `"true"` / `"false"`** (case-insensitive). Values like `"1"` raise `ValueError`, log a warning, and **silently fall back to `False` (fail-open)**. | Local inspection (`openinference.instrumentation.config`) |
| F14 | `tldextract 5.4.0` (used by Presidio's `EmailRecognizer`) attempts HTTPS GET to `publicsuffix.org` and `raw.githubusercontent.com` on first email extraction and writes a disk cache. Setting `TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS=""` disables HTTP requests and uses the bundled snapshot; `TLDEXTRACT_CACHE=""` disables disk cache writes (`DiskCache.enabled = bool(cache_dir)`). | Local empirical test (socket-blocked) |

Three architectural consequences follow immediately:

1. **Every local ML component serializes inference behind a lock.** `PIIRedactor`, `SentimentOperator`, and `IntentOperator` hold module-level `_inference_lock` locks, and `WhisperTranscriber` holds an instance-level `self._lock` (while `SummaryOperator` and `LLMIntentVerifier` are async I/O with no lock). Running `--workers N` in one container multiplies model RAM by `N` (4 × ~2.5 GiB = ~10 GiB) and triggers the MLflow cache race (#20). **Run 1 uvicorn worker per container** and scale horizontally with Cloud Run instances (`concurrency=4` on `convintel-api`, `concurrency=1` on `convintel-worker`).
2. **Spool files and decoded PCM compete for container RAM (F6).** On Cloud Run, `var/spool/audio` is in-memory tmpfs. A 128 MiB recording (`MAX_AUDIO_BYTES`) plus 1 hour of decoded stereo 16 kHz float32 PCM (`3600 × 16000 × 2 × 4 ≈ 460 MiB`) consumes **~590 MiB of RAM per active transcription** on top of loaded model weights (~2.2–2.8 GiB). Container memory must budget for both, and the spool volume needs an explicit `size_limit`.
3. **Offline safety requires fixing hidden touchpoints, not just `HF_HUB_OFFLINE=1`.** Our codebase audit found three gaps that would break or leak in a naive Docker build: `prompts.py:18` breaks non-editable wheel installs, `tldextract` calls out on first email (#47), and `uv sync --group ml` on Linux pulls ~3.5 GiB of CUDA 12.8 wheels into CPU images (ADR-0005).

---

## 1. Codebase audit: runtime model, network, and filesystem touchpoints

Every model load, outbound network call, and filesystem path in `src/convintel/` was audited against `main` (`0f7cbb0`).

| Subsystem & code location | Asset / external dependency | Size / footprint | Runtime network? | Filesystem touchpoint | Known issue / gap for T13 |
|---|---|---|---|---|---|
| **PII / spaCy** `operators/pii/engine.py:50-58` | `en_core_web_lg` 3.8.0 (wheel in `ml` group) | ~400 MB wheel / ~588 MB unpacked | None (refuses missing package) | Read from `site-packages` | Requires `ml` group (or runtime inference group, D2). Process-wide `_inference_lock` (`redactor.py:19`). |
| **PII / tldextract** `operators/pii/engine.py:58` → Presidio `EmailRecognizer:52` | Mozilla Public Suffix List (`tldextract 5.4.0`) | Bundled snapshot in wheel | **YES on first email** (`publicsuffix.org`, `raw.githubusercontent.com`) | Writes `$XDG_CACHE_HOME/python-tldextract` (or `site-packages/.suffix_cache` if `$HOME` unset) | **#47 (verified locally).** Mitigated in image via `ENV TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS=""` and `TLDEXTRACT_CACHE=""`; request code fix in Lane B. |
| **Sentiment** `operators/sentiment/model.py:38-51,133-165` | `cardiffnlp/twitter-roberta-base-sentiment-latest` @ `3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7` (5 files) | 502.4 MB (PR #45) | None (`snapshot_download(..., local_files_only=True)` + dir path avoids safetensors thread) | Reads `$HF_HOME/hub/models--cardiffnlp--.../snapshots/3216a57f...` | **#45/#46:** Uses `pytorch_model.bin` (`weights_only`). `transformers.pipeline` is called without `device=` (defaults to CPU even on GPU unless changed). No `cache_dir` override param (honors `HF_HOME`). |
| **Intent** `operators/intent/model.py:32,36,101-194` | Fine-tuned DistilBERT bundle (`intent_meta.json` + HF `save_pretrained`) | ~268 MB | **YES by default** (`models:/intent-classifier@champion` → HTTP to `MLFLOW_TRACKING_URI`) | Writes `~/.cache/convintel/models/<server>/<name>/v<N>` via `rmtree` + `rename` | **#20:** (1) `rmtree`+`rename` races across concurrent processes; (2) `build_pipeline()` (`pipeline/factory.py:34,37`) hardcodes `IntentOperator()` without passing a local `model_uri`; (3) `model.py:192` reads `get_settings().mlflow_tracking_uri` directly. Baking the bundle + adding `INTENT_MODEL_URI` eliminates both network and race. |
| **ASR / faster-whisper** `transcription/whisper.py:71-80,130-187` | `Systran/faster-whisper-small` @ `536b0662742c02347bc0e980a01041f333bce120` (4 files) + bundled Silero VAD ONNX | 486.2 MB (`model.bin` sha256 `3e305921...`, PR #63) | None (HF cache uses `local_files_only=True, token=False`; `model_path` uses dir directly) | Reads `$HF_HOME` or `WhisperSettings.model_path`; reads audio from spool | **#64:** `model_path` is unverified at runtime → verify all 4 files + `model.bin` sha256 at build time. **#17:** `WhisperSettings` not wired to `Settings`; GPU needs `libcublas.so.12` + `libcudnn.so.9` on `LD_LIBRARY_PATH`; full PCM decoded in RAM. **#23:** Lazy load on first call (no `warmup()`). |
| **Prompts** `llm/prompts.py:18` | `prompts/summary/v1.yaml`, `prompts/intent_verifier/v1.yaml` | < 10 KB | None | `Path(__file__).resolve().parents[3] / "prompts"` | **NEW FINDING:** Breaks in a non-editable wheel install (`parents[3]` becomes `.venv/lib/python3.12/prompts`). Prototype uses editable install (`/app/src/convintel` + `/app/prompts`); request `PROMPTS_DIR` setting or package-data from Lane D. |
| **Audio spool** `api/audio.py:25`, `api/main.py:59-61` | Ephemeral Twilio recordings / client audio | Up to 128 MiB/file (in-memory tmpfs on Cloud Run) | None | Relative `var/spool/audio` under CWD; `sweep_spool()` on startup | Must exist and be owned `0700` by non-root user. `spool_dir` not yet wired in `create_production_app()` (#27). |
| **LLM client** `llm/client.py:79-110` | Anthropic API (default `claude-haiku-4-5`) or Ollama | N/A | **YES on request** (`api.anthropic.com` HTTPS); **NONE on warmup** | None | Needs `ANTHROPIC_API_KEY` from Secret Manager. |
| **Twilio webhooks** `api/twilio.py:42-73` | Signature verification + recording/message fetch (T12 part 2) | N/A | Inbound webhooks; outbound Twilio REST in worker | None | **CRITICAL:** `create_production_app()` passes `public_base_url=None`. Behind Cloud Run's TLS-terminating GFE, `request.url` is `http://`, causing 100% 403 signature failures unless `PUBLIC_BASE_URL` is wired! |
| **Telemetry & OpenInference** `telemetry/tracing.py:46-91` | Arize Phoenix OTLP/HTTP + Prometheus `/metrics` | N/A | **YES** (`BatchSpanProcessor` → `PHOENIX_COLLECTOR_ENDPOINT/v1/traces`) | None | **#54:** Captures redacted conversation, summary, and verifier `reasoning` by default; `TraceConfig` fails open on `"1"` (F13). Lifespan `finally:` does not flush/shutdown `TracerProvider`. `/metrics` is mounted on the public FastAPI router. |
| **PyTorch / `ml` group** `pyproject.toml:43-65`, `uv.lock` | `torch 2.11.0+cu128`, `nvidia-*-cu12`, `datasets`, `matplotlib` | ~3.5–4.0 GB unpacked (CUDA wheels) | Build-time only | `.venv/lib/python3.12/site-packages` | **ADR-0005:** `uv.lock` binds Linux `torch` to `pytorch-cu128`, pulling full CUDA libs and training deps (`datasets`, `matplotlib`) into any `uv sync --group ml` build. Needs a production CPU/GPU dependency decision (D2). |

---

## 2. Cloud Run architecture

### 2.1 Service topology (aligned with T12 part 2)

```mermaid
flowchart LR
    Twilio[Twilio webhooks] -->|HTTPS, signed| API[Cloud Run: convintel-api<br/>public, request-based CPU]
    Clients[API clients] -->|HTTPS + IAM/Auth| API
    API -->|Unix socket /cloudsql| SQL[(Cloud SQL<br/>Postgres 17)]
    API -->|OIDC enqueue| Tasks[Cloud Tasks queue]
    Tasks -->|HTTPS + OIDC| Worker[Cloud Run: convintel-worker<br/>private IAM, concurrency=1]
    Worker -->|Unix socket /cloudsql| SQL
    Worker -->|HTTPS fetch| TwilioAPI[Twilio REST API]
    Worker -->|HTTPS| LLM[Anthropic API]
    API -->|HTTPS| LLM
    API & Worker -->|OTLP/HTTP| Phoenix[Arize Phoenix<br/>private service]
    API & Worker -.->|localhost:8080/metrics| GMP[GMP Sidecar →<br/>Cloud Monitoring / Grafana]
    Sched[Cloud Scheduler] -->|OIDC| Worker
    CD[GitHub Actions CD] -->|run job| Migrate[Cloud Run Job:<br/>convintel-migrate]
    Migrate -->|Unix socket| SQL
```

Two deployment phases, matching `docs/PLAN.md`:
* **Phase 1 (before T12 part 2 merges):** Deploy `convintel-api` alone (`API_ROLE=all`, synchronous `/v1/conversations` and `/v1/twilio/sms`). Cloud SQL and Cloud Tasks resources are either toggled off (`enable_async_worker = false`) or provisioned idle.
* **Phase 2 (once T12 part 2 merges):** Enable `convintel-worker` (`API_ROLE=worker`, private IAM invoker = `sa-tasks-invoker`), Cloud Tasks queue, Cloud SQL Postgres 17, Cloud Scheduler ticks (`/internal/reconcile`, `/internal/maintenance/sweep`), and `convintel-migrate` / `convintel-erase` Cloud Run Jobs — all built from the **same immutable image** (or CPU image for API, optional GPU image for worker).

| Service / Job | Ingress & auth | Billing | CPU / RAM / GPU | Concurrency | Min / Max instances | Timeout |
|---|---|---|---|---|---|---|
| `convintel-api` | Public (Twilio signed; client auth D9) | Request-based + Startup CPU Boost (F2, F4) | 4 vCPU, 8 GiB RAM, no GPU | 4 | 0 (or 1 for zero cold-start) / 5 (staging) or 10 (prod) | 90 s (120 s in Phase 1 `API_ROLE=all`) |
| `convintel-worker` (CPU baseline) | Internal / IAM (`sa-tasks-invoker`, `sa-scheduler`) | Request-based + Startup CPU Boost | 4 vCPU, 8 GiB RAM, no GPU | 1 | 0 / 5 | 1800 s (F12) |
| `convintel-worker` (GPU opt-in) | Internal / IAM | **Instance-based** (required by L4, F3) | 4 vCPU, 16 GiB RAM, 1× NVIDIA L4 | 1–2 | 0 / 2 | 1800 s |
| `convintel-migrate` (Job) | N/A (invoked by CD) | Job execution | 1 vCPU, 1 GiB RAM | N/A | 1 task | 300 s |

**Why 8 GiB RAM on CPU?** Resident memory breakdown **(assumption — verify in T15 load tests)**:
* Python + uvicorn + base libs + PyTorch CPU runtime: ~0.6 GiB
* `en_core_web_lg` spaCy pipeline: ~0.9 GiB
* RoBERTa sentiment (125M fp32): ~0.6 GiB
* DistilBERT intent (66M fp32): ~0.35 GiB
* faster-whisper `small` int8 (worker only): ~0.55 GiB
* Spool file (≤ 128 MiB tmpfs) + decoded 20–60 min stereo PCM (150–460 MiB) + inference activations + headroom: ~1.5–2.0 GiB
* **Total working set:** ~3.0–3.5 GiB on `convintel-api` (4 GiB is tight under concurrent requests; 8 GiB gives clean 2× OOM margin and allows 4 vCPU); ~4.5–5.5 GiB peak on `convintel-worker` → **8 GiB** with explicit `emptyDir` tmpfs `size_limit = "512Mi"` mounted at `/app/var/spool` (F6), with `AudioSpool` creating `/app/var/spool/audio` mode `0700` at startup so Cloud Run's mount does not override subdirectory permissions.

### 2.2 CPU vs GPU tradeoffs

Benchmarks already measured on the repo's 10 s stereo JFK fixture (`src/convintel/transcription/README.md`):

| Configuration | Measured Whisper RTF (cold / warm) | 20 min audio time (warm) | 60 min audio time (warm) | Cloud Run minimums & billing | Idle / active cost profile |
|---|---|---|---|---|---|
| **CPU baseline** (4 vCPU, 8 GiB, Whisper `int8`, `cpu_threads=4`) | 0.34 / 0.20 (Ryzen 9; Cloud Run vCPU may be ~1.5–2× slower **(assumption)** → ~0.30–0.40) | ~4–8 min (fits 30 min Cloud Tasks limit) | ~12–24 min (tight if vCPU is slower; exceeds SLO if RTF > 0.5) | Request-based billing; scales to 0; all regions | **$0 idle.** ~$0.015–$0.03 per 20 min call **(assumption)**. |
| **NVIDIA L4 GPU** (4 vCPU, 16 GiB, 1× L4, Whisper `float16`) | 0.84 / 0.037 (RTX 5060; L4 Ada Lovelace comparable **(assumption)**) | ~45 s | ~2.2 min (well under 30 min limit & 0.5 RTF SLO) | **Instance-based billing mandatory** (F3); scales to 0; limited regions (`europe-west4`, `europe-west1`, `us-central1`) | **$0 when scaled to 0**, but ~$0.80–$1.20/h while an instance is alive (including ~15 min scale-down tail unless tuned). |

**Recommendation (D1):** Start with **CPU baseline** for both `convintel-api` and `convintel-worker`, pairing it with `async_max_audio_duration_s = 1200` (20 min, matching `docs/design/T12-part2.md` D3) and validating real Cloud Run CPU RTF in T15. Keep `deploy/Dockerfile.gpu` and the `worker_enable_gpu` Terraform toggle ready so enabling L4 on `convintel-worker` alone is a config switch if T15 shows CPU p95 RTF > 0.5 or product requires 60-minute recordings. Never put a GPU on `convintel-api`: text-only PII + Sentiment + Intent take ~100–300 ms on CPU, dwarfed by the Anthropic LLM call (~1–2 s).

### 2.3 Cold start & warmup timeout budget

Cloud Run startup sequence for a new instance:
1. Container image mount/streaming from same-region Artifact Registry + container start (~3–8 s **(assumption)**; ~5 s extra on GPU for driver init, F3).
2. FastAPI lifespan (`api/main.py:56-76`): `telemetry.setup()` → `sweep_spool()` → `Pipeline.warmup()` (`asyncio.TaskGroup` warming PII, Sentiment, Intent, Summary, Verifier concurrently under `PIPELINE_WARMUP_TIMEOUT_S`).
3. Only after `Pipeline.warmup()` succeeds does `state.ready = True` and `GET /readyz` flip from `503` to `200`.

**Timeout invariant (must always hold):**

$$\text{Expected cold warmup (}\sim 15\text{–}30\text{ s)} \ll \texttt{PIPELINE\_WARMUP\_TIMEOUT\_S}\ (180\text{ s}) < \text{Cloud Run startup probe budget}\ (240\text{ s}) \le 600\text{ s (F1)}$$

* **Startup probe:** `http_get` on `GET /readyz` port `8080`, `initial_delay_seconds = 5`, `period_seconds = 10`, `timeout_seconds = 5`, `failure_threshold = 24` → **240 s** Cloud Run probe budget (`failureThreshold × periodSeconds = 240 s`, well within the 600 s hard cap F1). Setting `PIPELINE_WARMUP_TIMEOUT_S = 180` ensures a hung model fails loudly with `warmup_timeout:PipelineError` and emits our error log/span 60 s before Cloud Run kills the container.
* **Liveness probe:** `http_get` on `GET /healthz` port `8080`, `period_seconds = 30`, `timeout_seconds = 5`, `failure_threshold = 3`. Disabled by Cloud Run until startup succeeds (F1). Never point liveness at `/readyz` or at Postgres/Anthropic health so a transient upstream outage does not crash-loop healthy containers.
* **Startup CPU Boost:** Enabled (`startup_cpu_boost = true`, F2) so 4 vCPU boosts to 8 vCPU during parallel model loading.
* **Whisper warmup gap (#23):** Today `WhisperTranscriber` has no `warmup()` and loads lazily on first voice request. On `convintel-worker`, adding `WhisperTranscriber.warmup()` (request for Lane A / H) removes cold-load latency from the first voice job's RTF metric.
* **Min instances:** `0` in staging/portfolio (cost control, ~$0/mo idle); `1` optional in production if Twilio webhooks cannot tolerate a ~15–25 s cold start exceeding Twilio's 15 s read timeout (`docs/design/T12-part2.md` F1)! **Critical interaction:** Twilio's hard 15 s webhook timeout means `convintel-api` with `min_instances = 0` WILL time out the first webhook after scale-to-zero if cold start + model warmup exceeds 15 s! Options: (a) `min_instances = 1` on `convintel-api` (requires ~4 vCPU / 8 GiB idle cost if instance-based, or request-based min-instance idle rate which is ~10% of active rate **(assumption: check current GCP idle min-instance pricing)**), or (b) split `convintel-webhook` (lightweight no-ML ingest container, ~1 s cold start, scales to 0) from `convintel-api` / `convintel-worker`. Flagged explicitly in **D3**.

### 2.4 Secret Manager & IAM

* **No secrets in images, Terraform state, or plain env vars.** Terraform creates empty `google_secret_manager_secret` shells (`anthropic-api-key`, `twilio-auth-token`, `database-url`, optional `phoenix-api-key`); the human populates initial secret versions out-of-band (`gcloud secrets versions add`).
* **Pinned versions in production:** Cloud Run `secret_key_ref` references explicit numeric versions (`version = var.anthropic_key_version`) in production so revision rollbacks stay reproducible (F9); `:latest` allowed only in dev/staging.
* **Dedicated service accounts (least privilege):**
  * `sa-api`: `roles/secretmanager.secretAccessor` (on `anthropic-api-key`, `twilio-auth-token`, `database-url` only), `roles/cloudsql.client`, `roles/cloudtasks.enqueuer`, `roles/monitoring.metricWriter`.
  * `sa-worker`: `roles/secretmanager.secretAccessor` (on `anthropic-api-key`, `twilio-auth-token`, `database-url`), `roles/cloudsql.client`, `roles/monitoring.metricWriter`.
  * `sa-tasks-invoker`: `roles/run.invoker` on `convintel-worker` **only**.
  * `sa-migrate`: `roles/secretmanager.secretAccessor` (on `database-url` only), `roles/cloudsql.client`.
  * `sa-deployer` (GitHub Actions WIF): `roles/artifactregistry.writer`, `roles/run.developer`, `roles/iam.serviceAccountUser` scoped to the runtime SAs above.

### 2.5 Cloud SQL connectivity & migrations

* **Instance:** Cloud SQL for PostgreSQL 17 (`POSTGRES_17`, matching `infra/docker-compose.yml` `postgres:17.11-alpine`). Tier: `db-g1-small` (`max_connections = 50`, no SLA — staging only) or `db-custom-1-3840` (1 vCPU, 3.75 GiB, `max_connections = 100`, SLA-backed — required in `prod` and enforced by a Terraform precondition). Automated daily backups + Point-in-Time Recovery (PITR; transaction logs capped at 7 days on Cloud SQL Enterprise) with retention aligned to the GDPR erasure backup SLA (`docs/design/T12-part2.md` §4). SSL mode: `TRUSTED_CLIENT_CERTIFICATE_REQUIRED`.
* **Database user & auth:** Create the `convintel` database role out-of-band (`gcloud sql users create`) so no static password ever touches Terraform state; as a hardening follow-up, enable `cloudsql.iam_authentication = on` with `CLOUD_IAM_SERVICE_ACCOUNT` users to eliminate static DB passwords completely.
* **Connection path:** Built-in Cloud SQL Auth Proxy Unix socket mounted at `/cloudsql/<PROJECT>:<REGION>:<INSTANCE>` (F8). `DATABASE_URL` in Secret Manager uses libpq socket syntax:
  `postgresql://convintel:<url-encoded-pw>@/convintel?host=/cloudsql/<PROJECT>:<REGION>:<INSTANCE>`
  — works unchanged with `psycopg` 3 (async app); T12 part 2's `alembic/env.py` rewrites `postgresql://` → `postgresql+psycopg://` for Alembic (`docs/design/T12-part2.md` §3). No VPC connector cost required for Phase 1; Private Service Access (private IP) can be added later if compliance requires no public IP on Cloud SQL.
* **Connection budget (F8):**
  `(api_max_instances × api_db_pool_max) + (worker_max_instances × worker_db_pool_max) + migrate(2) + admin(5) ≤ Cloud SQL max_connections`
  * Staging (`db-g1-small`, `max_connections = 50`): `api` (5 × 5 = 25) + `worker` (5 × 2 = 10) + overhead (7) = **42 ≤ 50**.
  * Production (`db-custom-1-3840`, `max_connections = 100`): `api` (10 × 5 = 50) + `worker` (5 × 2 = 10) + overhead (7) = **67 ≤ 100**.
* **Migrations:** Never at app startup. CD executes `gcloud run jobs execute convintel-migrate --wait` (same container image, `alembic upgrade head`) before deploying or shifting traffic to a new revision. **Prerequisite from T12 part 2:** `alembic` and `psycopg[binary,pool]` must be declared in base `pyproject.toml` dependencies (not relied on transitively via `mlflow`, which D2 drops), and `alembic.ini` + `migrations/` must be copied into the Docker image.

### 2.6 Traffic splitting & T14 canary readiness

To satisfy `docs/ARCHITECTURE.md#deployment-and-releases` (10% canary by `pipeline_version`, 30 min SLO check, one-command rollback):
1. **Immutable image digests:** CD deploys `...@sha256:<digest>`, never mutable `:latest`.
2. **Revision stamping:** Every revision sets `PIPELINE_VERSION=<git-sha-short>` (or release tag) as an env var so `ConversationInsights.pipeline_version`, Postgres rows, and OTel spans cleanly partition stable vs canary traffic.
3. **Tag-then-split workflow (F10):**
   * Deploy new revision with `--no-traffic --tag canary` → smoke-test `https://canary---convintel-api-<hash>.a.run.app/readyz`. Note: because `convintel-worker` uses `INGRESS_TRAFFIC_INTERNAL_ONLY`, its canary `/readyz` smoke test must run from inside GCP (e.g. a Cloud Run Job or Cloud Build private step) rather than a public GitHub Actions runner.
   * Shift 10% traffic: `gcloud run services update-traffic convintel-api --to-tags canary=10`.
   * Promote to 100% after 30 min SLO window, or rollback in one command: `gcloud run services update-traffic convintel-api --to-revisions <stable>=100`.
4. **Terraform non-interference (F10):** `google_cloud_run_v2_service` includes `lifecycle { ignore_changes = [traffic, template[0].containers[0].image, client, client_version] }` so infrastructure Terraform runs never overwrite live canary splits.

### 2.7 Observability in production (Prometheus & Phoenix)

* **`/metrics` privacy gap:** `src/convintel/api/routes.py:86` mounts `GET /metrics` on the main FastAPI router. On public `convintel-api`, exposing `/metrics` unauthenticated leaks request volume, error rates, model names, and LLM spend.
  * **Recommendation (D5):** Add a `METRICS_ENABLED` (or separate internal metrics port `9090`) setting in `config.py`. On Cloud Run, bind Prometheus `/metrics` only to `127.0.0.1:9090` (unreachable through Cloud Run's ingress port `8080`) and scrape it from a **Managed Service for Prometheus (GMP) sidecar** container in the same Cloud Run service (F11), which ships startup/shutdown scrapes to Cloud Monitoring / Grafana. Keep `GET /metrics` on `:8080` in local dev (`infra/docker-compose.yml`).
* **Arize Phoenix:**
  * Deploy Phoenix as a separate **private** Cloud Run service (or small GCE VM if long-lived collector connections are preferred; Cloud Run with `min_instances=1` and Cloud SQL Postgres backend works cleanly for OTLP/HTTP).
  * Authenticate OTLP/HTTP export from `convintel-api`/`convintel-worker` via Cloud Run IAM identity tokens or Phoenix API key (`PHOENIX_API_KEY` in Secret Manager → `OTEL_EXPORTER_OTLP_HEADERS`), and restrict Phoenix UI access via IAM/IAP.
  * **Graceful span flush:** Request Lane E/H to call `tracer_provider.shutdown()` in FastAPI's lifespan `finally:` block (`api/main.py:76`) so Cloud Run's 10 s `SIGTERM` grace period flushes `BatchSpanProcessor` before exit.
  * Set Phoenix trace retention ≤ `insights_retention_days` (e.g. 30–90 days) to align with GDPR deletion (#54, T12 part 2 D9).

---

## 3. Container image strategy

### 3.1 Baking models vs GCS FUSE vs runtime downloads

| Criterion | A. Baked in OCI image (recommended) | B. GCS FUSE read-only mount (F7) | C. Runtime download (HF / MLflow) |
|---|---|---|---|
| **Offline runtime (`--network none`)** | **Yes.** Zero external calls for weights. | No (depends on GCS API availability at startup & read). | **Prohibited** by `AGENTS.md` rule 11 (external hubs); MLflow fails if server down. |
| **Canary / rollback immutability (T14)** | **Atomic.** One `@sha256:` image digest pins code + prompts + exact model weights + calibration `intent_meta.json`. | Mutable bucket objects unless every revision mounts a versioned prefix (operational drift risk). | Mutable `@champion` alias breaks rollback determinism. |
| **Cold start speed** | Fastest (same-region Artifact Registry streaming, local filesystem reads). | Slower: FUSE HTTP range reads for ~1.85 GB weights + stat overhead. | Slowest + thundering herd + MLflow cache race (#20). |
| **Image size & storage cost (F5)** | ~3.5–4.5 GB (CPU torch) / ~7–8 GB (CUDA). No Cloud Run size limit; ~$0.35–$0.80/mo per image in Artifact Registry ($0.10/GiB-mo). | ~1.5–2.0 GB base image + GCS storage. | ~1.5–2.0 GB base image. |
| **Build time** | Cached in Docker layer cache (model layer only rebuilds when pins change). | Fast builds. | Fast builds. |

**Recommendation (D4):** **Bake all four pinned models into the OCI image** in a dedicated cached Docker stage (`models`) ordered *before* copying `src/` and `prompts/`, so code-only deploys reuse the cached ~1.85 GB model layer and rebuild in seconds. Revisit GCS FUSE only if future models exceed ~10 GB.

### 3.2 Exact model pins & build-time verification (#63, #64)

| Model | Source & pin | Files verified at build time | Integrity check |
|---|---|---|---|
| **Whisper ASR** (`Systran/faster-whisper-small`) | Commit `536b0662742c02347bc0e980a01041f333bce120` (`whisper.py:76-80`) | `config.json`, `model.bin`, `tokenizer.json`, `vocabulary.txt` (~486.2 MB) | Exact file set (rejects shadow files like extra `preprocessor_config.json`), non-empty regular files, `blobs/` symlink confinement, **AND `model.bin` SHA-256 = `3e305921506d8872816023e4c273e75d2419fb89b24da97b4fe7bce14170d671`** (#64). Works for both HF cache (`--hf-home`) and `--whisper-model-path`! |
| **Sentiment** (`cardiffnlp/twitter-roberta-base-sentiment-latest`) | Commit `3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7` (`sentiment/model.py:41-50`) | `config.json`, `merges.txt`, `pytorch_model.bin`, `special_tokens_map.json`, `vocab.json` (~502.4 MB) | Exact file set (rejects unverified shadow `model.safetensors`), non-empty regular files, `blobs/` symlink confinement, optional `--sentiment-sha256-manifest` JSON verification (populate exact `pytorch_model.bin` sha256 in PR-4). |
| **Intent DistilBERT** | Exported champion bundle passed via BuildKit named context (`--build-context intent-bundle=...`) | `intent_meta.json`, `config.json`, weights (`model.safetensors` or `pytorch_model.bin`), tokenizer vocab (`tokenizer.json`/`vocab.txt`) (~268 MB) | Validates `intent_meta.json` via `read_bundle_meta()` (Pydantic schema) + asserts `config.json` declares `num_labels`/`id2label` matching `meta.labels` in exact order. |
| **PII spaCy** | `en_core_web_lg` 3.8.0 wheel (`pyproject.toml:65`) | Installed Python package | `spacy.util.is_package("en_core_web_lg")` check. |
| **Prompts, tldextract & privacy env** | `prompts/summary/v1.yaml`, `prompts/intent_verifier/v1.yaml`, bundled PSL, runtime env | YAML validation + offline TLD extraction + OpenInference `TraceConfig` | `load_prompt("summary", 1)` & `load_prompt("intent_verifier", 1)`; socket-blocked `tldextract.extract()` with `TLDEXTRACT_CACHE=""`; `TraceConfig().hide_inputs is True and hide_outputs is True` (catches F13 `"1"` fail-open trap). |

Implemented in [`deploy/scripts/verify_models.py`](../../deploy/scripts/verify_models.py) and executed as a mandatory `RUN` step in the **final non-root `USER convintel` stage** of `deploy/Dockerfile` and `deploy/Dockerfile.gpu` (verifying non-root file readability and copied artifacts before the image finishes building). Base images (`PYTHON_IMAGE`, `UV_IMAGE`) must be pinned by `@sha256:<digest>` before merging PR-4.

### 3.3 PyTorch CPU vs CUDA wheels & `uv.lock` (ADR-0005)

Auditing `pyproject.toml:43-65` and `uv.lock` revealed a concrete build constraint:
* `uv.lock` resolves `torch` on Linux to **`torch 2.11.0+cu128`** from `https://download.pytorch.org/whl/cu128`, pulling `nvidia-cublas-cu12`, `nvidia-cudnn-cu12`, `nvidia-cufft-cu12`, etc. (~3.5 GB unpacked), plus `datasets` and `matplotlib` (training-only).
* Because we cannot edit `pyproject.toml` / `uv.lock` in this design task, our `deploy/Dockerfile` documents two clean build paths:
  1. **Immediate (lockfile-exact):** `uv sync --frozen --no-dev --group ml` works today with zero `pyproject.toml` changes, but carries CUDA wheels even in a CPU container (acceptable for the GPU image `deploy/Dockerfile.gpu`, wasteful ~3 GB bloat for CPU).
  2. **Recommended for T13 implementation (D2):** Human adds two dedicated runtime dependency groups (or extras) in `pyproject.toml` — e.g. `ml-runtime` (inference deps only: `en-core-web-lg`, `faster-whisper`, `huggingface-hub`, `transformers`, `torch`, dropping `datasets`, `matplotlib`, and `mlflow` when the intent bundle is baked!) with a CPU torch index option (`pytorch-cpu`, ~200 MB wheel vs ~3.5 GB CUDA wheels) for CPU images and `pytorch-cu128` for GPU images.
* **CUDA loader path (#17):** In `deploy/Dockerfile.gpu`, we set `LD_LIBRARY_PATH` to include `/app/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:/app/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib` (the exact path verified in `src/convintel/transcription/README.md:176`), preventing CTranslate2's silent `libcublas.so.12` fallback to CPU int8.

### 3.4 Prompts path bug (`src/convintel/llm/prompts.py:18`)

`PROMPTS_DIR = Path(__file__).resolve().parents[3] / "prompts"` assumes `convintel` is imported from `/app/src/convintel/`. If installed as a standard non-editable wheel into `/app/.venv/lib/python3.12/site-packages/convintel/`, `parents[3]` resolves to `/app/.venv/lib/python3.12/prompts`, crashing startup!
* **In `deploy/Dockerfile` today (no `src/` edits):** We install the project editable (`uv sync --frozen --no-dev` default installs workspace packages editable pointing at `/app/src/convintel`) and copy `/app/prompts` alongside `/app/src`, verified by `verify_models.py --check-prompts`.
* **Long-term fix (request to Lane D / human):** Wire `Settings.prompts_dir: Path | None = None` or bundle `prompts/` as package data (`importlib.resources`).

---

## 4. Telemetry, logging, and PII privacy defaults (#54, #46)

### 4.1 OpenInference payload hiding (#54)

Current state (`src/convintel/telemetry/tracing.py:85`): `LangChainInstrumentor().instrument(tracer_provider=provider)` runs with default `TraceConfig()` (`hide_inputs=False`, `hide_outputs=False`), exporting redacted conversation text, LLM summaries, and intent-verifier `reasoning` + repair messages to Phoenix.

**Verified quirk (F13):** `TraceConfig._cast_value()` only accepts `"true"` / `"false"` strings; setting `OPENINFERENCE_HIDE_INPUTS=1` silently falls back to `False`!

**Proposed production design (defense in depth):**
1. **Code default (Lane E + human `config.py`, D6):** Add `telemetry_hide_llm_payloads: bool = True` (`TELEMETRY_HIDE_LLM_PAYLOADS`) to `Settings`. In `telemetry.setup()`, build `TraceConfig(hide_inputs=settings.telemetry_hide_llm_payloads, hide_outputs=settings.telemetry_hide_llm_payloads)` and pass `config=trace_config` explicitly to `LangChainInstrumentor().instrument(tracer_provider=provider, config=trace_config)`.
   * Verified in `openinference-instrumentation 0.1.70` `TraceConfig.mask()`: `hide_inputs=True, hide_outputs=True` replaces `input.value` / `output.value` / `llm.prompts` / `llm.choices` with `"__REDACTED__"` and drops `llm.input_messages.*`, `llm.output_messages.*`, and `llm.tools.*` — while **preserving** `llm.model_name`, `llm.token_count.*`, `openinference.span.kind`, and our custom `convintel` attributes (`conversation.id`, `operator.version`, `prompt.version`, `llm.cost_usd`).
   * Local dev convenience: set `TELEMETRY_HIDE_LLM_PAYLOADS=false` in `.env.example` (or keep `true` everywhere and let developers flip it in local `.env` when debugging Phoenix — D6).
2. **Container env defense in depth (already in `deploy/Dockerfile` and `deploy/terraform/main.tf`):** Set `OPENINFERENCE_HIDE_INPUTS="true"` and `OPENINFERENCE_HIDE_OUTPUTS="true"` in both the Dockerfile and Cloud Run service env vars so even before `config.py` is updated, production containers hide LLM payloads immediately.
3. **Test impact (`tests/pipeline/test_pipeline_integration.py:153`):**
   * That test currently asserts `any("<EMAIL_ADDRESS>" in text for text in exported)` for non-vacuity. With payload hiding enabled, that assertion fails because `input.value` becomes `"__REDACTED__"`.
   * Update the test (in the #54 PR) to split into two explicit checks:
     1. With `telemetry_hide_llm_payloads=True` (production default): assert that `openinference.span.kind == "LLM"` spans exist with `input.value == "__REDACTED__"` and `llm.token_count.prompt > 0` (proving capture is active), AND assert that neither any conversation text nor a planted verifier `reasoning` sentinel appears in any exported span attribute.
     2. With `telemetry_hide_llm_payloads=False` (local dev mode): preserve the existing `<EMAIL_ADDRESS>` / no-raw-PII assertion.

### 4.2 Uvicorn & startup error hygiene (#46 item 3)

* Run uvicorn with `--workers 1 --timeout-graceful-shutdown 8 --no-server-header --no-access-log` (keeps graceful shutdown within Cloud Run's 10 s `SIGTERM` window so lifespan `finally:` can flush OTel spans, and lets Cloud Run's load balancer emit structured HTTP logs without query-string PII risk).
* Disable FastAPI interactive schema routes (`/docs`, `/redoc`, `/openapi.json`) in production (`docs_url=None, redoc_url=None, openapi_url=None` controlled by a setting) so public ingress does not expose internal API metadata.
* **Startup provisioning hints (#46 item 3):** Currently `api/main.py:69` logs only `"<operator>:<ErrorType>"`, so provisioning hints only appear in uvicorn's raw traceback — which should be suppressed in production so no third-party exception message ever reaches Cloud Logging. Proposal: add an optional `safe_hint: str | None = None` field on `ConvIntelError` (populated only from fixed internal templates, never conversation text) and log it in `_lifespan` alongside the label (request for human/Lane H).

### 4.3 Container hardening

* Non-root user `convintel` (UID `10001`, GID `10001`), no shell needed at runtime.
* Read-only ownership (`root:convintel`, `0555`/`0444`) on `/app/src`, `/app/prompts`, `/app/.venv`, and `/opt/convintel/hf-cache` + `/opt/convintel/models`; only `/app/var/spool/audio` is writable (`convintel:convintel`, `0700`).
* Forced offline env defaults: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `HF_HUB_DISABLE_TELEMETRY=1`, `TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS=""`, `TLDEXTRACT_CACHE=""`.

---

## 5. CI/CD workflow design

* **Authentication:** GitHub Actions → GCP **Workload Identity Federation (WIF)** (OIDC). Zero exported JSON service account keys.
* **Pipeline stages (on push to `main` or release tag):**
  1. Existing CI checks (`ruff`, `pyright`, `pytest -q`, `uv lock --check`) + T11 eval gate (when ready).
  2. Build container image (`deploy/Dockerfile`) using Artifact Registry / GitHub Actions BuildKit cache; build automatically executes `deploy/scripts/verify_models.py`.
  3. **Offline smoke test in CI:** `docker run --rm --network none <image> python deploy/scripts/verify_models.py ...` plus uvicorn startup check with mocked LLM key (verifying zero network calls during boot/warmup).
  4. Push image to Artifact Registry by immutable digest `@sha256:...` and run Artifact Analysis / Trivy vulnerability scan (fail on `CRITICAL`).
  5. Execute `gcloud run jobs execute convintel-migrate --wait` (once T12 part 2 migrations exist).
  6. Deploy new Cloud Run revision with `--no-traffic --tag canary` → smoke-test `/readyz` on canary URL → hand off to T14 canary promotion workflow.

---

## 6. `Settings` and env additions requested from the human

`src/convintel/config.py` is human-owned and was **not** modified here. The following additions (beyond those already proposed in `docs/design/T12-part2.md` §8) are needed to wire T13 cleanly:

| Field | Env var | Type | Default | Validation / notes |
|---|---|---|---|---|
| `public_base_url` | `PUBLIC_BASE_URL` | `HttpUrl \| None` | `None` | Required in prod for Twilio signature validation behind Cloud Run GFE (`api/twilio.py:67`). |
| `audio_spool_dir` | `AUDIO_SPOOL_DIR` | `Path` | `Path("var/spool/audio")` | Passed to `create_app(spool_dir=...)` (#27). |
| `intent_model_uri` | `INTENT_MODEL_URI` | `str` | `"models:/intent-classifier@champion"` | Passed to `IntentOperator(model_uri=...)` in `build_pipeline()`. Set to `/opt/convintel/models/intent/bundle` in prod image to eliminate MLflow runtime dependency & race (#20). |
| `whisper_model_path` | `WHISPER_MODEL_PATH` | `Path \| None` | `None` | Optional override for `WhisperSettings.model_path`; if `None`, uses pinned HF cache (`HF_HOME`). |
| `whisper_device` | `WHISPER_DEVICE` | `Literal["cpu", "cuda"]` | `"cpu"` | Passed to `WhisperSettings(device=...)` (#17). |
| `whisper_cpu_threads` | `WHISPER_CPU_THREADS` | `int` | `4` | `ge=1`; set to match Cloud Run vCPU allocation. |
| `telemetry_hide_llm_payloads` | `TELEMETRY_HIDE_LLM_PAYLOADS` | `bool` | `True` (D6) | Passed to OpenInference `TraceConfig(hide_inputs=..., hide_outputs=...)` (#54). |
| `pipeline_version` | `PIPELINE_VERSION` | `str` | `convintel.__version__` | Stamped per Cloud Run revision (git SHA / release) for T14 canary metrics & insights. |
| `prompts_dir` | `PROMPTS_DIR` | `Path \| None` | `None` | Overrides `Path(__file__).resolve().parents[3] / "prompts"` for wheel installs (Lane D). |
| `metrics_enabled` | `METRICS_ENABLED` | `bool` | `True` | Or `metrics_port: int \| None` to bind `/metrics` on loopback only in prod (D5). |

Each added field must also be added to `.env.example` (enforced by unit tests).

---

## 7. Requests for other lanes

| Lane / Owner | Request | Tracking |
|---|---|---|
| **Human (`config.py`, `pyproject.toml`)** | Add Settings fields from §6; decide `ml-runtime` CPU vs CUDA dependency group (D2); decide `database_url: SecretStr` (T12 part 2 D8); add `deploy/scripts` to `[tool.pyright] include` (and move verifier tests to `tests/deploy/` or add to `testpaths`) so CI runs them; add root `.dockerignore` for legacy builder defense-in-depth. | T13, ADR-0005 |
| **Lane A (`transcription/`)** | Add `WhisperTranscriber.warmup()` so worker cold-loads ASR during startup probe rather than first request; document build-time `verify_models.py` in `transcription/README.md`. | #17, #23, #64 |
| **Lane B (`operators/pii/`, `operators/sentiment/`)** | Subclass Presidio's `EmailRecognizer` (whose `__init__` accepts no `tldextract` parameter) to override `validate_result()` with `tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)` and replace it in `RecognizerRegistry` for non-container offline safety; decide `.bin` vs `safetensors` and explicit `device=` on sentiment pipeline. | #47, #46 |
| **Lane C (`operators/intent/`)** | Pass `tracking_uri` explicitly in `get_intent_model` (#20); add `fcntl.flock` fallback if MLflow runtime caching is ever kept. | #20 |
| **Lane D (`llm/prompts.py`)** | Support `PROMPTS_DIR` / package data so non-editable wheel installs locate `prompts/*.yaml`. | New finding |
| **Lane E (`telemetry/`)** | Wire `TraceConfig(hide_inputs=..., hide_outputs=...)` from `Settings` in `setup()`, expose `shutdown()` for lifespan teardown, update `test_pipeline_integration.py:153` + add sentinel leak test. | #54 |
| **Lane H (`api/`, `pipeline/factory.py`)** | Wire `public_base_url`, `audio_spool_dir` (creating `audio/` subdir with `0700` under mounted `/app/var/spool`), `intent_model_uri`, `WhisperSettings`, `pipeline_version` in `create_production_app()` / `build_pipeline()`; call `telemetry.shutdown()` in lifespan `finally:`; isolate `/metrics` from public ingress (D5); disable `/docs`/`/redoc`/`/openapi.json` in prod; declare `alembic` + `psycopg[binary,pool]` in base deps and copy `migrations/` + `alembic.ini` into Docker image in T12 part 2; surface safe startup hints (#46). | #17, #27, #46 |

---

## 8. Proposed PR stack breakdown

Once human decisions D1–D11 are settled, implement T13 in small, reviewable PRs (~250–400 lines each):

| # | Branch | Scope | Depends on |
|---|---|---|---|
| **PR-1 (this PR)** | `docs/T13-deploy-design` | Design doc (`docs/design/T13-deploy.md`), multi-stage `deploy/Dockerfile` + `deploy/Dockerfile.gpu`, `deploy/scripts/verify_models.py` + tests, Terraform draft (`deploy/terraform/`), `deploy/README.md`. | None |
| **PR-2** | `chore/T13a-config-wiring` | Human-approved `config.py` + `.env.example` additions, `build_pipeline()` / `create_production_app()` wiring, `prompts.py` path fix, `pyproject.toml` `ml-runtime` CPU/GPU group split (D2). | PR-1 decisions |
| **PR-3** | `fix/T13b-privacy-telemetry` | #54 (`TraceConfig` default hiding + updated integration & sentinel tests), #47 (`tldextract` offline code fix), `tracer_provider.shutdown()` in lifespan, `/metrics` isolation (D5). | PR-2 |
| **PR-4** | `feat/T13c-docker-ci` | GitHub Actions image build + `--network none` offline runtime smoke test + Artifact Registry push + vulnerability scan. | PR-2, PR-3 |
| **PR-5** | `feat/T13d-terraform-apply` | Finalized Terraform (remote GCS backend, WIF pool, Cloud Run, Secret Manager, Cloud SQL, Cloud Tasks, GMP sidecar) + `deploy/` CD workflow (`--no-traffic --tag canary`). | PR-4, T12 part 2 (for worker/SQL) |

---

## 9. Decisions for the human

| # | Decision | Options | Recommendation |
|---|---|---|---|
| **D1** | Compute tier for `convintel-api` and `convintel-worker` | (a) CPU baseline for both (4 vCPU, 8 GiB) + opt-in L4 GPU for worker later; (b) L4 GPU on worker from day 1 | **(a) CPU baseline for both**; re-evaluate L4 after T15 measures real Cloud Run CPU RTF. |
| **D2** | PyTorch & `ml` dependency group in production images (ADR-0005) | (a) Add `ml-runtime` group (no `datasets`/`matplotlib`/`mlflow`) with CPU torch index for CPU image and `cu128` for GPU image; (b) Keep `uv sync --group ml` as-is (~3.5 GB CUDA bloat in CPU image) | **(a)** — saves ~3 GB per CPU image and removes training deps from production. |
| **D3** | `convintel-api` cold start vs Twilio's hard 15 s webhook timeout | (a) `min_instances = 1` on `convintel-api`; (b) Split lightweight no-ML `convintel-webhook` service (scales to 0, ~1 s cold start) once T12 part 2 lands; (c) `min_instances = 0` + Twilio retry overrides (accepting first-hit timeout) | **(b)** for Phase 2 (zero idle cost, fast webhook acks); **(c)** for Phase 1 dev/staging, **(a)** only if production Phase 1 traffic needs zero cold-start latency. |
| **D4** | Model storage strategy | (a) Bake all 4 pinned models into OCI image; (b) Mount read-only GCS FUSE bucket | **(a) Bake into image** — atomic canary/rollback digests, true `--network none` offline operation, faster cold start. |
| **D5** | Securing `/metrics` on public Cloud Run | (a) Serve `/metrics` on internal-only loopback port (`127.0.0.1:9090`) scraped by GMP sidecar; (b) Disable `/metrics` publicly and export OTLP metrics; (c) Keep `/metrics` on `:8080` behind API auth | **(a) Internal loopback port + GMP sidecar** — zero changes to existing `prometheus_client` metrics, zero public leak. |
| **D6** | `TELEMETRY_HIDE_LLM_PAYLOADS` default (#54) | (a) `True` in `Settings` default, set `false` in `.env.example` for local Phoenix debugging; (b) `True` everywhere (explicit opt-in in personal `.env`) | **(b) `True` everywhere** (fail-closed by default; developers opt in locally when inspecting prompts). |
| **D7** | GCP region | `europe-west4` (Netherlands) vs `europe-west1` (Belgium) vs `us-central1` (Iowa) | **`europe-west1` or `europe-west4`** (EU data residency for GDPR, low CO₂, both support Cloud Run L4 GPU if D1 flips later, F3). |
| **D8** | Arize Phoenix hosting | (a) Private Cloud Run service + Cloud SQL `phoenix` DB; (b) Managed Arize Phoenix Cloud; (c) Skip Phoenix in initial GCP deploy, keep Cloud Trace only | **(a) Private Cloud Run + shared Cloud SQL instance** (keeps ADR-0003 self-hosted, EU residency, low cost). |
| **D9** | Public API authentication on `POST /v1/conversations` | (a) Cloud Run IAM (requires separate public service for Twilio webhooks); (b) API key / JWT middleware in FastAPI; (c) Keep `/v1/conversations` private until client auth is designed | **(a) / (c)** — keep `/v1/conversations` behind IAM or disable in public Phase 1 until auth is decided; Twilio webhooks already verify HMAC signatures. |
| **D10** | Terraform state backend | (a) GCS bucket with versioning + uniform bucket-level access (pre-created manually); (b) Local state | **(a) Versioned GCS bucket** (never commit `.tfstate`). |
| **D11** | Sentiment weights format (#46 item 1) | Stay on `pytorch_model.bin` + `weights_only` vs pin `refs/pr/43` safetensors | Stay on pinned `3216a57f...` for T13 (one variable at a time); revisit in a dedicated Lane B pin-bump PR. |

---

## 10. Verification log (verified locally vs unverified)

| Check | Status | Evidence / Notes |
|---|---|---|
| Existing unit tests, lint, type-check (`pytest -q`, `ruff`, `pyright`) | **Verified locally** | 676 passed, 3 skipped, 0 ruff issues, 0 pyright errors (`uv run --no-sync`). |
| Issue #47 (`tldextract 5.4.0` runtime network attempt & env fix) | **Verified locally** | Default config attempted DNS/HTTPS to `publicsuffix.org` and `raw.githubusercontent.com` on first email; setting `TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS=""` and `TLDEXTRACT_CACHE=""` succeeded with blocked sockets and zero network calls. |
| Issue #54 (`openinference-instrumentation 0.1.70` `TraceConfig` behavior) | **Verified locally** | Inspected `TraceConfig.mask()` and `_cast_value()`; confirmed `"1"` silently fails open to `False`, while `hide_inputs=True, hide_outputs=True` redacts payloads and preserves model/token attributes. |
| `prompts.py:18` non-editable wheel path bug | **Verified by code inspection** | `Path(__file__).resolve().parents[3] / "prompts"` resolves inside `.venv/lib/python3.12/prompts` if installed non-editably. |
| `deploy/scripts/verify_models.py` (Whisper #64 sha256, Sentiment, Intent, Prompts, offline `tldextract`, privacy env) | **Verified locally** | 18 unit tests passing in `deploy/scripts/test_verify_models.py` (corrupted sha256, shadow files, missing files, broken/escaped symlinks, swapped intent labels, OpenInference `"1"` fail-open trap, socket-blocked `tldextract`), plus `ruff` & `pyright` clean. |
| Adversarial subagent review (security, reproducibility, Terraform v6, codebase accuracy) | **Verified locally** | Caught and fixed 4 CRITICAL, 7 HIGH, 6 MEDIUM, and 3 LOW issues (including intent bundle baking via `--build-context`, deployer SA IAM bindings, WIF `pull_request_target` + numeric repo ID hardening, layer-cache/copy-up separation, non-root final-stage verification, Cloud SQL connection budget & tier precondition, and `deploy/terraform/.gitignore`). |
| Local `docker build` & `docker run --network none` | **NOT verified in this session** | Docker Desktop WSL2 integration is not enabled in this WSL distro (`/usr/bin/docker` returns *"The command 'docker' could not be found in this WSL 2 distro"*). Must be verified on a host with Docker active (or in CI) before merging PR-4. |
| Cloud Run cold start timings & CPU Whisper RTF on GCP vCPU | **Unverified (assumption)** | No real cloud deployment performed per task constraints; measure in T15. |
| `terraform validate` / `terraform plan` | **NOT verified in this session** | `terraform` CLI is not installed in this environment; HCL syntax was reviewed statically and via adversarial subagent review. |

---

## Sources

1. Google Cloud, *Configure container health checks (probes) for Cloud Run*: https://cloud.google.com/run/docs/configuring/healthchecks
2. Google Cloud, *Configure startup CPU boost for Cloud Run*: https://cloud.google.com/run/docs/configuring/services/cpu#startup-boost
3. Google Cloud, *Configure GPU for Cloud Run services*: https://cloud.google.com/run/docs/configuring/services/gpu
4. Google Cloud, *Cloud Run pricing*: https://cloud.google.com/run/pricing
5. Google Cloud, *Cloud Run billing settings*: https://cloud.google.com/run/docs/configuring/billing-settings
6. Google Cloud, *Cloud Run container runtime contract & quotas*: https://cloud.google.com/run/quotas
7. Google Cloud, *Artifact Registry pricing*: https://cloud.google.com/artifact-registry/pricing
8. Google Cloud, *Use in-memory volume mounts in Cloud Run*: https://cloud.google.com/run/docs/configuring/services/in-memory-volumes
9. Google Cloud, *Use Cloud Storage volume mounts (GCS FUSE) in Cloud Run*: https://cloud.google.com/run/docs/configuring/services/cloud-storage-volume-mounts
10. Google Cloud, *Connect from Cloud Run to Cloud SQL for PostgreSQL*: https://cloud.google.com/sql/docs/postgres/connect-run
11. Google Cloud, *Configure secrets for Cloud Run services*: https://cloud.google.com/run/docs/configuring/services/secrets
12. Google Cloud, *Rollouts, rollbacks, and traffic migration in Cloud Run*: https://cloud.google.com/run/docs/rollouts-rollbacks-traffic-migration
13. Terraform Registry, *`google_cloud_run_v2_service` resource*: https://registry.terraform.io/providers/hashicorp/google/latest/docs/resources/cloud_run_v2_service
14. Google Cloud, *Use the Prometheus sidecar for Cloud Run*: https://cloud.google.com/run/docs/monitoring/using-prometheus
15. Google Cloud, *Cloud Run request timeout*: https://cloud.google.com/run/docs/configuring/request-timeout
