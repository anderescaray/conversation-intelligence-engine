# T13 Terraform draft — Cloud Run, Artifact Registry, Secret Manager, Cloud SQL, Cloud Tasks,
# Cloud Scheduler, and Workload Identity Federation.
# See docs/design/T13-deploy.md for architecture rationale and Decisions D1-D11.
#
# NOTE: This is a pre-implementation draft. Do NOT run `terraform apply` until the human:
#   1. Resolves D1-D11,
#   2. Creates the versioned GCS state bucket,
#   3. Populates initial Secret Manager versions out-of-band, and
#   4. Creates the `convintel` Cloud SQL user out-of-band (or adopts Cloud SQL IAM DB auth).

locals {
  name_prefix     = "convintel-${var.environment}"
  worker_image    = coalesce(var.worker_image, var.api_image)
  enable_database = var.enable_database || var.enable_async_worker

  common_labels = {
    app         = "convintel"
    environment = var.environment
    managed_by  = "terraform"
  }

  # Required GCP APIs for a fresh project.
  required_apis = toset([
    "artifactregistry.googleapis.com",
    "cloudscheduler.googleapis.com",
    "cloudtasks.googleapis.com",
    "iam.googleapis.com",
    "iamcredentials.googleapis.com",
    "monitoring.googleapis.com",
    "run.googleapis.com",
    "secretmanager.googleapis.com",
    "sqladmin.googleapis.com",
    "sts.googleapis.com",
  ])

  # Shared non-secret env vars for API and worker revisions.
  common_env = {
    LLM_PROVIDER                       = var.llm_provider
    LLM_MODEL                          = var.llm_model
    PHOENIX_COLLECTOR_ENDPOINT         = var.phoenix_collector_endpoint
    TWILIO_ACCOUNT_SID                 = var.twilio_account_sid
    PIPELINE_VERSION                   = var.pipeline_version
    PIPELINE_WARMUP_TIMEOUT_S          = "180"
    INTENT_VERIFIER_ENABLED            = "false"
    INTENT_MODEL_URI                   = "/opt/convintel/models/intent/bundle"
    AUDIO_SPOOL_DIR                    = "/app/var/spool/audio"
    HF_HOME                            = "/opt/convintel/hf-cache"
    HF_HUB_OFFLINE                     = "1"
    TRANSFORMERS_OFFLINE               = "1"
    TLDEXTRACT_PUBLIC_SUFFIX_LIST_URLS = ""
    TLDEXTRACT_CACHE                   = ""
    # Issue #54 (F13): fail-closed OpenInference payload hiding ("true" exact string required).
    OPENINFERENCE_HIDE_INPUTS          = "true"
    OPENINFERENCE_HIDE_OUTPUTS         = "true"
    TELEMETRY_HIDE_LLM_PAYLOADS        = "true"
  }
}

# ---------------------------------------------------------------------------
# Enable required GCP APIs (safe on destroy)
# ---------------------------------------------------------------------------
resource "google_project_service" "apis" {
  for_each           = local.required_apis
  project            = var.project_id
  service            = each.value
  disable_on_destroy = false
}

# ---------------------------------------------------------------------------
# Artifact Registry (same-region pulls to Cloud Run incur zero egress charges)
# ---------------------------------------------------------------------------
resource "google_artifact_registry_repository" "containers" {
  location      = var.region
  repository_id = "${local.name_prefix}-images"
  format        = "DOCKER"
  description   = "Conversation Intelligence Engine container images"
  labels        = local.common_labels

  # Keep tagged release images so canary rollbacks never lose active digests.
  cleanup_policies {
    id     = "keep-release-tags"
    action = "KEEP"
    condition {
      tag_state    = "TAGGED"
      tag_prefixes = ["release-", "v"]
    }
  }

  cleanup_policies {
    id     = "keep-recent-versions"
    action = "KEEP"
    most_recent_versions {
      keep_count = 10
    }
  }

  cleanup_policies {
    id     = "delete-untagged-old"
    action = "DELETE"
    condition {
      tag_state  = "UNTAGGED"
      older_than = "2592000s" # 30 days
    }
  }

  depends_on = [google_project_service.apis]
}

# ---------------------------------------------------------------------------
# Least-privilege Service Accounts
# ---------------------------------------------------------------------------
resource "google_service_account" "api" {
  account_id   = "${local.name_prefix}-api"
  display_name = "ConvIntel API runtime (${var.environment})"
  depends_on   = [google_project_service.apis]
}

resource "google_service_account" "worker" {
  account_id   = "${local.name_prefix}-worker"
  display_name = "ConvIntel async worker runtime (${var.environment})"
  depends_on   = [google_project_service.apis]
}

resource "google_service_account" "tasks_invoker" {
  account_id   = "${local.name_prefix}-tasks"
  display_name = "Cloud Tasks OIDC invoker for ConvIntel worker (${var.environment})"
  depends_on   = [google_project_service.apis]
}

resource "google_service_account" "scheduler" {
  account_id   = "${local.name_prefix}-sched"
  display_name = "Cloud Scheduler OIDC invoker for maintenance endpoints (${var.environment})"
  depends_on   = [google_project_service.apis]
}

resource "google_service_account" "migrate" {
  account_id   = "${local.name_prefix}-migrate"
  display_name = "ConvIntel Alembic migration job (${var.environment})"
  depends_on   = [google_project_service.apis]
}

resource "google_service_account" "deployer" {
  account_id   = "${local.name_prefix}-cd"
  display_name = "GitHub Actions keyless CD deployer (${var.environment})"
  depends_on   = [google_project_service.apis]
}

# Monitoring writer role for GMP sidecar metrics export (T13-deploy.md §2.7)
resource "google_project_iam_member" "monitoring_writers" {
  for_each = toset([
    google_service_account.api.email,
    google_service_account.worker.email,
  ])
  project = var.project_id
  role    = "roles/monitoring.metricWriter"
  member  = "serviceAccount:${each.value}"
}

# ---------------------------------------------------------------------------
# Secret Manager shells (values added out-of-band; never stored in Terraform state)
# ---------------------------------------------------------------------------
resource "google_secret_manager_secret" "anthropic_api_key" {
  secret_id = "${local.name_prefix}-anthropic-api-key"
  labels    = local.common_labels
  replication {
    auto {}
  }
  depends_on = [google_project_service.apis]
}

resource "google_secret_manager_secret" "twilio_auth_token" {
  secret_id = "${local.name_prefix}-twilio-auth-token"
  labels    = local.common_labels
  replication {
    auto {}
  }
  depends_on = [google_project_service.apis]
}

resource "google_secret_manager_secret" "database_url" {
  count     = local.enable_database ? 1 : 0
  secret_id = "${local.name_prefix}-database-url"
  labels    = local.common_labels
  replication {
    auto {}
  }
  depends_on = [google_project_service.apis]
}

resource "google_secret_manager_secret_iam_member" "api_anthropic" {
  secret_id = google_secret_manager_secret.anthropic_api_key.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.api.email}"
}

resource "google_secret_manager_secret_iam_member" "api_twilio" {
  secret_id = google_secret_manager_secret.twilio_auth_token.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.api.email}"
}

resource "google_secret_manager_secret_iam_member" "api_db" {
  count     = local.enable_database ? 1 : 0
  secret_id = google_secret_manager_secret.database_url[0].id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.api.email}"
}

resource "google_secret_manager_secret_iam_member" "worker_anthropic" {
  count     = var.enable_async_worker ? 1 : 0
  secret_id = google_secret_manager_secret.anthropic_api_key.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.worker.email}"
}

resource "google_secret_manager_secret_iam_member" "worker_twilio" {
  count     = var.enable_async_worker ? 1 : 0
  secret_id = google_secret_manager_secret.twilio_auth_token.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.worker.email}"
}

resource "google_secret_manager_secret_iam_member" "worker_db" {
  count     = var.enable_async_worker ? 1 : 0
  secret_id = google_secret_manager_secret.database_url[0].id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.worker.email}"
}

resource "google_secret_manager_secret_iam_member" "migrate_db" {
  count     = local.enable_database ? 1 : 0
  secret_id = google_secret_manager_secret.database_url[0].id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.migrate.email}"
}

# ---------------------------------------------------------------------------
# Cloud SQL for PostgreSQL 17 (Unix socket access via built-in Auth Proxy)
# ---------------------------------------------------------------------------
resource "google_sql_database_instance" "postgres" {
  count               = local.enable_database ? 1 : 0
  name                = "${local.name_prefix}-pg"
  region              = var.region
  database_version    = "POSTGRES_17"
  deletion_protection = var.sql_deletion_protection

  settings {
    tier              = var.sql_tier
    availability_type = var.environment == "prod" ? "REGIONAL" : "ZONAL"
    disk_autoresize   = true
    user_labels       = local.common_labels

    backup_configuration {
      enabled                        = true
      point_in_time_recovery_enabled = true
      # Cloud SQL Enterprise caps transaction_log_retention_days at 7.
      transaction_log_retention_days = min(var.sql_backup_retention_days, 7)
      backup_retention_settings {
        retained_backups = var.sql_backup_retention_days
      }
    }

    ip_configuration {
      ipv4_enabled = true # Auth Proxy Unix socket; migrate to Private Service Access if required
      # Require client certs on any direct IP connection (Auth Proxy presents ephemeral certs).
      ssl_mode = "TRUSTED_CLIENT_CERTIFICATE_REQUIRED"
    }
  }

  lifecycle {
    precondition {
      condition     = var.environment != "prod" || !contains(["db-f1-micro", "db-g1-small"], var.sql_tier)
      error_message = "Shared-core tiers (db-f1-micro, db-g1-small) lack Cloud SQL SLA and cap max_connections at 25/50; use db-custom-1-3840 or larger in prod."
    }
  }

  depends_on = [google_project_service.apis]
}

resource "google_sql_database" "convintel" {
  count    = local.enable_database ? 1 : 0
  name     = "convintel"
  instance = google_sql_database_instance.postgres[0].name
}

# NOTE: Create DB role `convintel` out-of-band (`gcloud sql users create convintel ...`) and store
# its socket URL in Secret Manager (`database-url`) so passwords never enter Terraform state.

resource "google_project_iam_member" "cloudsql_clients" {
  for_each = local.enable_database ? toset([
    google_service_account.api.email,
    google_service_account.worker.email,
    google_service_account.migrate.email,
  ]) : toset([])
  project = var.project_id
  role    = "roles/cloudsql.client"
  member  = "serviceAccount:${each.value}"
}

# ---------------------------------------------------------------------------
# Cloud Tasks queue (aligned with docs/design/T12-part2.md)
# ---------------------------------------------------------------------------
resource "google_cloud_tasks_queue" "ingest" {
  count    = var.enable_async_worker ? 1 : 0
  name     = "${local.name_prefix}-ingest"
  location = var.region

  rate_limits {
    max_dispatches_per_second = 5
    max_concurrent_dispatches = var.worker_max_instances
  }

  retry_config {
    max_attempts       = 10
    max_retry_duration = "14400s" # 4 hours; DB job_max_attempts (5) is the stricter inner cap
    min_backoff        = "5s"
    max_backoff        = "300s"
    max_doublings      = 5
  }

  depends_on = [google_project_service.apis]
}

# Scoped strictly to the ingest queue (not project-wide).
resource "google_cloud_tasks_queue_iam_member" "api_tasks_enqueuer" {
  count    = var.enable_async_worker ? 1 : 0
  project  = var.project_id
  location = google_cloud_tasks_queue.ingest[0].location
  name     = google_cloud_tasks_queue.ingest[0].name
  role     = "roles/cloudtasks.enqueuer"
  member   = "serviceAccount:${google_service_account.api.email}"
}

resource "google_service_account_iam_member" "api_act_as_tasks_invoker" {
  count              = var.enable_async_worker ? 1 : 0
  service_account_id = google_service_account.tasks_invoker.name
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.api.email}"
}

# ---------------------------------------------------------------------------
# Cloud Run Service: convintel-worker (private IAM-only, CPU or opt-in L4 GPU)
# Defined before convintel-api so api can receive worker URI as CLOUD_TASKS_WORKER_URL.
# ---------------------------------------------------------------------------
resource "google_cloud_run_v2_service" "worker" {
  count               = var.enable_async_worker ? 1 : 0
  name                = "${local.name_prefix}-worker"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_INTERNAL_ONLY"
  deletion_protection = var.environment == "prod"
  labels              = local.common_labels

  template {
    service_account                  = google_service_account.worker.email
    timeout                          = "1800s" # Matches Cloud Tasks max dispatchDeadline (F12)
    max_instance_request_concurrency = 1       # Protects ASR PCM RAM & per-process locks
    gpu_zonal_redundancy_disabled    = var.worker_enable_gpu ? true : null

    scaling {
      min_instance_count = 0
      max_instance_count = var.worker_max_instances
    }

    dynamic "node_selector" {
      for_each = var.worker_enable_gpu ? [1] : []
      content {
        accelerator = "nvidia-l4"
      }
    }

    volumes {
      name = "cloudsql"
      cloud_sql_instance {
        instances = [google_sql_database_instance.postgres[0].connection_name]
      }
    }

    volumes {
      name = "spool"
      empty_dir {
        medium     = "MEMORY"
        size_limit = "512Mi" # Explicit cap so runaway writes fail with ENOSPC, not container OOM (F6)
      }
    }

    containers {
      name  = "worker"
      image = local.worker_image

      ports {
        container_port = 8080
      }

      resources {
        limits = merge(
          {
            cpu    = "4"
            memory = var.worker_enable_gpu ? "16Gi" : "8Gi"
          },
          var.worker_enable_gpu ? { "nvidia.com/gpu" = "1" } : {},
        )
        # GPU instances require instance-based billing (cpu_idle = false, F3).
        cpu_idle          = !var.worker_enable_gpu
        startup_cpu_boost = true # Supported on both CPU and NVIDIA L4; speeds parallel model load
      }

      volume_mounts {
        name       = "cloudsql"
        mount_path = "/cloudsql"
      }

      # Mounted at /app/var/spool so AudioSpool creates /app/var/spool/audio with mode 0700 (M4).
      volume_mounts {
        name       = "spool"
        mount_path = "/app/var/spool"
      }

      dynamic "env" {
        for_each = merge(local.common_env, {
          API_ROLE            = "worker"
          DB_POOL_MAX_SIZE    = "2"
          WHISPER_DEVICE      = var.worker_enable_gpu ? "cuda" : "cpu"
          WHISPER_CPU_THREADS = "4"
        })
        content {
          name  = env.key
          value = env.value
        }
      }

      env {
        name = "ANTHROPIC_API_KEY"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.anthropic_api_key.secret_id
            version = var.anthropic_api_key_version
          }
        }
      }

      env {
        name = "TWILIO_AUTH_TOKEN"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.twilio_auth_token.secret_id
            version = var.twilio_auth_token_version
          }
        }
      }

      env {
        name = "DATABASE_URL"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.database_url[0].secret_id
            version = var.database_url_version
          }
        }
      }

      startup_probe {
        initial_delay_seconds = 5
        period_seconds        = 10
        timeout_seconds       = 5
        failure_threshold     = 24
        http_get {
          path = "/readyz"
          port = 8080
        }
      }

      liveness_probe {
        period_seconds    = 30
        timeout_seconds   = 5
        failure_threshold = 3
        http_get {
          path = "/healthz"
          port = 8080
        }
      }
    }
  }

  traffic {
    type    = "TRAFFIC_TARGET_ALLOCATION_TYPE_LATEST"
    percent = 100
  }

  # NOTE (M3): Because image is ignored for CD/T14 canary compatibility, toggling
  # worker_enable_gpu must be paired with a CD deploy of the GPU image digest.
  lifecycle {
    ignore_changes = [
      client,
      client_version,
      template[0].containers[0].image,
      traffic,
    ]
  }

  depends_on = [
    google_project_service.apis,
    google_secret_manager_secret_iam_member.worker_anthropic,
    google_secret_manager_secret_iam_member.worker_twilio,
    google_secret_manager_secret_iam_member.worker_db,
  ]
}

resource "google_cloud_run_v2_service_iam_member" "worker_tasks_invoker" {
  count    = var.enable_async_worker ? 1 : 0
  location = google_cloud_run_v2_service.worker[0].location
  name     = google_cloud_run_v2_service.worker[0].name
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.tasks_invoker.email}"
}

resource "google_cloud_run_v2_service_iam_member" "worker_scheduler_invoker" {
  count    = var.enable_async_worker ? 1 : 0
  location = google_cloud_run_v2_service.worker[0].location
  name     = google_cloud_run_v2_service.worker[0].name
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.scheduler.email}"
}

# ---------------------------------------------------------------------------
# Cloud Scheduler maintenance jobs (aligned with docs/design/T12-part2.md §4 & §6)
# ---------------------------------------------------------------------------
resource "google_cloud_scheduler_job" "reconcile" {
  count       = var.enable_async_worker ? 1 : 0
  name        = "${local.name_prefix}-reconcile"
  description = "Re-enqueue stuck ingest_job rows (outbox safety net)"
  schedule    = "*/5 * * * *"
  time_zone   = "UTC"
  region      = var.region

  http_target {
    http_method = "POST"
    uri         = "${google_cloud_run_v2_service.worker[0].uri}/internal/reconcile"
    oidc_token {
      service_account_email = google_service_account.scheduler.email
      audience              = google_cloud_run_v2_service.worker[0].uri
    }
  }

  depends_on = [
    google_project_service.apis,
    google_cloud_run_v2_service_iam_member.worker_scheduler_invoker,
  ]
}

resource "google_cloud_scheduler_job" "maintenance_sweep" {
  count       = var.enable_async_worker ? 1 : 0
  name        = "${local.name_prefix}-sweep"
  description = "Daily GDPR retention and audio spool TTL sweep"
  schedule    = "0 3 * * *"
  time_zone   = "UTC"
  region      = var.region

  http_target {
    http_method = "POST"
    uri         = "${google_cloud_run_v2_service.worker[0].uri}/internal/maintenance/sweep"
    oidc_token {
      service_account_email = google_service_account.scheduler.email
      audience              = google_cloud_run_v2_service.worker[0].uri
    }
  }

  depends_on = [
    google_project_service.apis,
    google_cloud_run_v2_service_iam_member.worker_scheduler_invoker,
  ]
}

# ---------------------------------------------------------------------------
# Cloud Run Service: convintel-api (CPU baseline, T14 canary-ready)
# ---------------------------------------------------------------------------
resource "google_cloud_run_v2_service" "api" {
  name                = "${local.name_prefix}-api"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = var.environment == "prod"
  labels              = local.common_labels

  template {
    service_account                  = google_service_account.api.email
    timeout                          = var.enable_async_worker ? "90s" : "120s" # > LLMClient 60s timeout
    max_instance_request_concurrency = 4

    scaling {
      min_instance_count = var.api_min_instances
      max_instance_count = var.api_max_instances
    }

    dynamic "volumes" {
      for_each = local.enable_database ? [1] : []
      content {
        name = "cloudsql"
        cloud_sql_instance {
          instances = [google_sql_database_instance.postgres[0].connection_name]
        }
      }
    }

    volumes {
      name = "spool"
      empty_dir {
        medium     = "MEMORY"
        size_limit = "512Mi"
      }
    }

    containers {
      name  = "api"
      image = var.api_image

      ports {
        container_port = 8080
      }

      resources {
        limits = {
          cpu    = "4"
          memory = "8Gi"
        }
        cpu_idle          = true # Request-based billing
        startup_cpu_boost = true # 4 -> 8 vCPU during parallel model warmup (F2)
      }

      dynamic "volume_mounts" {
        for_each = local.enable_database ? [1] : []
        content {
          name       = "cloudsql"
          mount_path = "/cloudsql"
        }
      }

      volume_mounts {
        name       = "spool"
        mount_path = "/app/var/spool"
      }

      dynamic "env" {
        for_each = merge(
          local.common_env,
          {
            API_ROLE         = var.enable_async_worker ? "api" : "all"
            PUBLIC_BASE_URL  = var.public_base_url
            DB_POOL_MAX_SIZE = "5"
          },
          var.enable_async_worker ? {
            JOB_QUEUE_BACKEND           = "cloud_tasks"
            CLOUD_TASKS_QUEUE           = google_cloud_tasks_queue.ingest[0].id
            CLOUD_TASKS_WORKER_URL      = google_cloud_run_v2_service.worker[0].uri
            CLOUD_TASKS_SERVICE_ACCOUNT = google_service_account.tasks_invoker.email
          } : {
            JOB_QUEUE_BACKEND = "inline"
          },
        )
        content {
          name  = env.key
          value = env.value
        }
      }

      env {
        name = "ANTHROPIC_API_KEY"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.anthropic_api_key.secret_id
            version = var.anthropic_api_key_version
          }
        }
      }

      env {
        name = "TWILIO_AUTH_TOKEN"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.twilio_auth_token.secret_id
            version = var.twilio_auth_token_version
          }
        }
      }

      dynamic "env" {
        for_each = local.enable_database ? [1] : []
        content {
          name = "DATABASE_URL"
          value_source {
            secret_key_ref {
              secret  = google_secret_manager_secret.database_url[0].secret_id
              version = var.database_url_version
            }
          }
        }
      }

      # Startup probe budget: failure_threshold * period_seconds = 24 * 10s = 240s
      # (> PIPELINE_WARMUP_TIMEOUT_S=180s, <= Cloud Run 600s limit).
      startup_probe {
        initial_delay_seconds = 5
        period_seconds        = 10
        timeout_seconds       = 5
        failure_threshold     = 24
        http_get {
          path = "/readyz"
          port = 8080
        }
      }

      liveness_probe {
        period_seconds    = 30
        timeout_seconds   = 5
        failure_threshold = 3
        http_get {
          path = "/healthz"
          port = 8080
        }
      }
    }
  }

  traffic {
    type    = "TRAFFIC_TARGET_ALLOCATION_TYPE_LATEST"
    percent = 100
  }

  lifecycle {
    precondition {
      condition     = (!var.allow_unauthenticated_api && var.twilio_account_sid == "") || startswith(var.public_base_url, "https://")
      error_message = "public_base_url must be an https:// origin whenever Twilio webhooks or unauthenticated ingress are enabled (GFE terminates TLS; missing PUBLIC_BASE_URL causes 100% 403)."
    }

    # T14 canary compatibility: CD updates image digests and traffic splits without fighting Terraform.
    ignore_changes = [
      client,
      client_version,
      template[0].containers[0].image,
      traffic,
    ]
  }

  depends_on = [
    google_project_service.apis,
    google_secret_manager_secret_iam_member.api_anthropic,
    google_secret_manager_secret_iam_member.api_twilio,
    google_secret_manager_secret_iam_member.api_db,
  ]
}

# WARNING (Decision D5 & D9): Do NOT enable allow_unauthenticated_api until `/metrics` is isolated
# from public ingress, `/docs`/`/openapi.json` are disabled, and `POST /v1/conversations` is gated.
resource "google_cloud_run_v2_service_iam_member" "api_public" {
  count    = var.allow_unauthenticated_api ? 1 : 0
  location = google_cloud_run_v2_service.api.location
  name     = google_cloud_run_v2_service.api.name
  role     = "roles/run.invoker"
  member   = "allUsers"
}

# ---------------------------------------------------------------------------
# Cloud Run Job: convintel-migrate (Alembic migrations run in CD before traffic shift)
# Requires T12 part 2 to declare alembic + psycopg in base deps and copy migrations/ into image.
# ---------------------------------------------------------------------------
resource "google_cloud_run_v2_job" "migrate" {
  count               = local.enable_database ? 1 : 0
  name                = "${local.name_prefix}-migrate"
  location            = var.region
  deletion_protection = var.environment == "prod"
  labels              = local.common_labels

  template {
    template {
      service_account = google_service_account.migrate.email
      timeout         = "300s"
      max_retries     = 1

      volumes {
        name = "cloudsql"
        cloud_sql_instance {
          instances = [google_sql_database_instance.postgres[0].connection_name]
        }
      }

      containers {
        image   = var.api_image
        command = ["alembic"]
        args    = ["upgrade", "head"]

        resources {
          limits = {
            cpu    = "1"
            memory = "1Gi"
          }
        }

        volume_mounts {
          name       = "cloudsql"
          mount_path = "/cloudsql"
        }

        env {
          name = "DATABASE_URL"
          value_source {
            secret_key_ref {
              secret  = google_secret_manager_secret.database_url[0].secret_id
              version = var.database_url_version
            }
          }
        }
      }
    }
  }

  lifecycle {
    ignore_changes = [
      client,
      client_version,
      template[0].template[0].containers[0].image,
    ]
  }

  depends_on = [
    google_project_service.apis,
    google_secret_manager_secret_iam_member.migrate_db,
  ]
}

# ---------------------------------------------------------------------------
# Workload Identity Federation + least-privilege deployer IAM (C2, C3)
# ---------------------------------------------------------------------------
resource "google_iam_workload_identity_pool" "github" {
  workload_identity_pool_id = "${local.name_prefix}-github"
  display_name              = "GitHub Actions (${var.environment})"
  depends_on                = [google_project_service.apis]
}

resource "google_iam_workload_identity_pool_provider" "github" {
  workload_identity_pool_id          = google_iam_workload_identity_pool.github.workload_identity_pool_id
  workload_identity_pool_provider_id = "github-oidc"
  display_name                       = "GitHub OIDC"

  oidc {
    issuer_uri = "https://token.actions.githubusercontent.com"
  }

  attribute_mapping = {
    "google.subject"                = "assertion.sub"
    "attribute.repository"          = "assertion.repository"
    "attribute.repository_id"       = "assertion.repository_id"
    "attribute.repository_owner_id" = "assertion.repository_owner_id"
    "attribute.ref"                 = "assertion.ref"
    "attribute.job_workflow_ref"    = "assertion.job_workflow_ref"
    "attribute.event_name"          = "assertion.event_name"
  }

  # Pins immutable repo/owner IDs, exact CD workflow, main/release tags, and safe events
  # (explicitly blocks pull_request_target and non-CD workflows).
  attribute_condition = join(" && ", [
    "assertion.repository_owner_id == '${var.github_repository_owner_id}'",
    "assertion.repository_id == '${var.github_repository_id}'",
    "assertion.job_workflow_ref.startsWith('${var.github_repository}/.github/workflows/cd.yml@')",
    "(assertion.ref == 'refs/heads/main' || assertion.ref.startsWith('refs/tags/v'))",
    "assertion.event_name in ['push', 'workflow_dispatch']",
  ])
}

resource "google_service_account_iam_member" "wif_deployer" {
  service_account_id = google_service_account.deployer.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "principalSet://iam.googleapis.com/${google_iam_workload_identity_pool.github.name}/attribute.repository_id/${var.github_repository_id}"
}

# Least-privilege CD permissions for `deployer` SA (C2):
resource "google_artifact_registry_repository_iam_member" "deployer_ar_writer" {
  project    = var.project_id
  location   = google_artifact_registry_repository.containers.location
  repository = google_artifact_registry_repository.containers.name
  role       = "roles/artifactregistry.writer"
  member     = "serviceAccount:${google_service_account.deployer.email}"
}

resource "google_cloud_run_v2_service_iam_member" "deployer_api" {
  location = google_cloud_run_v2_service.api.location
  name     = google_cloud_run_v2_service.api.name
  role     = "roles/run.developer"
  member   = "serviceAccount:${google_service_account.deployer.email}"
}

resource "google_cloud_run_v2_service_iam_member" "deployer_worker" {
  count    = var.enable_async_worker ? 1 : 0
  location = google_cloud_run_v2_service.worker[0].location
  name     = google_cloud_run_v2_service.worker[0].name
  role     = "roles/run.developer"
  member   = "serviceAccount:${google_service_account.deployer.email}"
}

resource "google_cloud_run_v2_job_iam_member" "deployer_migrate" {
  count    = local.enable_database ? 1 : 0
  location = google_cloud_run_v2_job.migrate[0].location
  name     = google_cloud_run_v2_job.migrate[0].name
  role     = "roles/run.developer"
  member   = "serviceAccount:${google_service_account.deployer.email}"
}

resource "google_service_account_iam_member" "deployer_act_as_runtime" {
  for_each = toset([
    google_service_account.api.name,
    google_service_account.worker.name,
    google_service_account.migrate.name,
  ])
  service_account_id = each.value
  role               = "roles/iam.serviceAccountUser"
  member             = "serviceAccount:${google_service_account.deployer.email}"
}
