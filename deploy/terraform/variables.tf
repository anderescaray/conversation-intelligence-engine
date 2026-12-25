variable "project_id" {
  description = "GCP project ID."
  type        = string
}

variable "region" {
  description = "GCP region (D7: europe-west1 or europe-west4 support EU residency and Cloud Run L4 GPUs)."
  type        = string
  default     = "europe-west4"
}

variable "environment" {
  description = "Deployment environment label (staging | prod)."
  type        = string
  default     = "staging"

  validation {
    condition     = contains(["staging", "prod"], var.environment)
    error_message = "environment must be 'staging' or 'prod'."
  }
}

variable "api_image" {
  description = "Initial bootstrap container image digest for convintel-api (subsequent deploys handled by CD)."
  type        = string
}

variable "worker_image" {
  description = "Initial bootstrap container image digest for convintel-worker (defaults to api_image when null)."
  type        = string
  default     = null
}

variable "enable_async_worker" {
  description = "Provision convintel-worker, Cloud Tasks queue, and Cloud Scheduler maintenance jobs (Phase 2 once T12 part 2 lands)."
  type        = bool
  default     = true
}

variable "enable_database" {
  description = "Provision Cloud SQL Postgres 17 and convintel-migrate job (set false for Phase 1 stateless API before T12 part 2)."
  type        = bool
  default     = true
}

variable "worker_enable_gpu" {
  description = "Attach 1x NVIDIA L4 GPU to convintel-worker (Decision D1). Forces instance-based billing and >=16Gi RAM."
  type        = bool
  default     = false
}

variable "api_min_instances" {
  description = "Minimum warm instances for convintel-api (Decision D3: 0 for dev/staging, 1 if Twilio 15s cold-start SLA needed)."
  type        = number
  default     = 0
}

variable "api_max_instances" {
  description = "Maximum convintel-api instances (sized with db_pool_max_size=5 against Cloud SQL max_connections; default 5 fits db-g1-small's 50-connection cap)."
  type        = number
  default     = 5
}

variable "worker_max_instances" {
  description = "Maximum convintel-worker instances (sized with db_pool_max_size=2 against Cloud SQL max_connections)."
  type        = number
  default     = 5
}

variable "allow_unauthenticated_api" {
  description = "Grant roles/run.invoker to allUsers on convintel-api. Keep false until D5 (/metrics isolation) and D9 (POST /v1/conversations auth) are implemented."
  type        = bool
  default     = false
}

variable "public_base_url" {
  description = "Public HTTPS origin Twilio signs webhooks against (e.g. https://api.example.com). Required when allow_unauthenticated_api=true or twilio_account_sid is set."
  type        = string
  default     = ""
}

variable "phoenix_collector_endpoint" {
  description = "Private Arize Phoenix OTLP/HTTP collector URL."
  type        = string
}

variable "twilio_account_sid" {
  description = "Twilio Account SID (AC...); non-secret identifier required for webhook validation (#17)."
  type        = string
  default     = ""

  validation {
    condition     = var.twilio_account_sid == "" || can(regex("^AC[0-9a-fA-F]{32}$", var.twilio_account_sid))
    error_message = "twilio_account_sid must be empty or match ^AC[0-9a-fA-F]{32}$."
  }
}

variable "llm_provider" {
  description = "LLM provider for convintel.llm.client."
  type        = string
  default     = "anthropic"
}

variable "llm_model" {
  description = "LLM model identifier."
  type        = string
  default     = "claude-haiku-4-5"
}

variable "pipeline_version" {
  description = "Initial pipeline_version label stamped on revisions (overridden per release by CD/T14)."
  type        = string
  default     = "0.1.0"
}

variable "anthropic_api_key_version" {
  description = "Pinned Secret Manager version for anthropic-api-key (use numeric version in prod)."
  type        = string
  default     = "latest"
}

variable "twilio_auth_token_version" {
  description = "Pinned Secret Manager version for twilio-auth-token (use numeric version in prod)."
  type        = string
  default     = "latest"
}

variable "database_url_version" {
  description = "Pinned Secret Manager version for database-url (use numeric version in prod)."
  type        = string
  default     = "latest"
}

variable "sql_tier" {
  description = "Cloud SQL PostgreSQL 17 machine tier (shared-core db-f1-micro/db-g1-small are rejected in prod because they lack SLA and cap max_connections at 25/50)."
  type        = string
  default     = "db-g1-small"
}

variable "sql_backup_retention_days" {
  description = "Cloud SQL automated backup retention in days (aligned with GDPR erasure backup SLA; PITR transaction logs capped at 7 days on Cloud SQL Enterprise)."
  type        = number
  default     = 7

  validation {
    condition     = var.sql_backup_retention_days >= 1 && var.sql_backup_retention_days <= 365
    error_message = "sql_backup_retention_days must be between 1 and 365."
  }
}

variable "sql_deletion_protection" {
  description = "Prevent accidental Cloud SQL deletion (set true in prod)."
  type        = bool
  default     = true
}

variable "github_repository" {
  description = "GitHub repo in 'owner/name' format allowed to deploy via Workload Identity Federation."
  type        = string
  default     = "anderescaray/conversation-intelligence-engine"

  validation {
    condition     = can(regex("^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$", var.github_repository))
    error_message = "github_repository must be in 'owner/repo' format without special characters."
  }
}

variable "github_repository_id" {
  description = "Immutable numeric GitHub repository ID (pinned in WIF OIDC condition against repo-rename hijacking)."
  type        = string

  validation {
    condition     = can(regex("^[0-9]+$", var.github_repository_id))
    error_message = "github_repository_id must be a numeric GitHub repository ID."
  }
}

variable "github_repository_owner_id" {
  description = "Immutable numeric GitHub repository owner ID (pinned in WIF OIDC condition)."
  type        = string

  validation {
    condition     = can(regex("^[0-9]+$", var.github_repository_owner_id))
    error_message = "github_repository_owner_id must be a numeric GitHub owner ID."
  }
}
