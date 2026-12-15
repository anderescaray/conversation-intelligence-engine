# Deployment artifacts (T13 preparation)

Production container definitions, build-time model integrity verification (#64), and a Terraform
draft for Google Cloud Run. See [`docs/design/T13-deploy.md`](../docs/design/T13-deploy.md) for
the full architecture, codebase audit, and open human decisions (`D1`–`D11`).

## Layout

| Path | Purpose |
|---|---|
| `Dockerfile` | Multi-stage CPU baseline image (`runtime-base` fast smoke target; `runtime-cpu` default with baked pinned models and final non-root verification). |
| `Dockerfile.dockerignore` | BuildKit-scoped ignore file keeping `.env`, `.git`, `.venv`, keys, tests, and Terraform state out of build context. |
| `Dockerfile.gpu` | Documented NVIDIA L4 CUDA 12.8 worker variant exporting `LD_LIBRARY_PATH` for `libcublas.so.12` / `libcudnn.so.9` (#17). |
| `Dockerfile.gpu.dockerignore` | BuildKit-scoped ignore file for `Dockerfile.gpu`. |
| `scripts/verify_models.py` | Build-time verifier checking Whisper #64 `model.bin` sha256 & 4 pinned files (no shadow files), Sentiment #45 snapshot, Intent bundle metadata & `id2label` order, spaCy package, YAML prompts, offline `tldextract` (#47), and fail-closed OpenInference privacy env (#54). |
| `scripts/test_verify_models.py` | Offline unit tests for `verify_models.py`. |
| `terraform/` | Cloud Run v2 (`api`, `worker`, `migrate` job), Artifact Registry, Secret Manager shells, Cloud SQL Postgres 17, Cloud Tasks, Cloud Scheduler, and hardened GitHub Actions WIF draft. |

## Local build and `--network none` verification

Run all Docker commands from the **repository root** with **BuildKit enabled** (`DOCKER_BUILDKIT=1`,
default in Docker ≥ 23; required so `deploy/Dockerfile.dockerignore` and `--build-context` apply):

```bash
# 1. Fast base target (no multi-GB ML weights): verifies editable layout, prompts, tldextract, privacy env
DOCKER_BUILDKIT=1 docker build \
  -f deploy/Dockerfile --target runtime-base \
  -t convintel:base .
docker run --rm --network none convintel:base \
  python /app/deploy/scripts/verify_models.py \
    --skip-whisper --skip-sentiment \
    --check-prompts --check-offline-tldextract --check-privacy-env --json

# 2. Full CPU baseline target (requires exported champion Intent bundle via --build-context)
DOCKER_BUILDKIT=1 docker build \
  -f deploy/Dockerfile --target runtime-cpu \
  --build-context intent-bundle=/path/to/exported/intent/bundle \
  -t convintel:cpu .
docker run --rm --network none convintel:cpu \
  python /app/deploy/scripts/verify_models.py \
    --hf-home /opt/convintel/hf-cache \
    --intent-bundle /opt/convintel/models/intent/bundle \
    --check-spacy --check-prompts --check-offline-tldextract --check-privacy-env --json

# 3. Verify an explicit Whisper model_path directory against the pin & LFS sha256 (#64)
uv run python deploy/scripts/verify_models.py \
  --whisper-model-path /path/to/whisper-small --skip-sentiment --json

# 4. GPU worker variant (NVIDIA L4 / CUDA 12.8)
DOCKER_BUILDKIT=1 docker build \
  -f deploy/Dockerfile.gpu \
  --build-context intent-bundle=/path/to/exported/intent/bundle \
  -t convintel:gpu .
```

## Running verifier tests (no Docker, no network)

```bash
uv run --no-sync pytest -q deploy/scripts/test_verify_models.py
uv run --no-sync ruff check deploy/scripts
uv run --no-sync pyright deploy/scripts
```

## Verification status

* **Verified locally:** `deploy/scripts/verify_models.py` and `deploy/scripts/test_verify_models.py`
  (unit-tested offline with synthetic fixtures, corrupted sha256, shadow files, missing files,
  broken/escaped symlinks, swapped intent labels, OpenInference `"1"` fail-open trap, and
  socket-blocked `tldextract`).
* **Not verified in this environment:** `docker build` / `docker run --network none` (Docker
  Desktop WSL2 integration is not enabled in this WSL distro) and `terraform validate` (`terraform`
  CLI not installed). Run the commands above on a Docker-enabled host or in CI before merging PR-4.
