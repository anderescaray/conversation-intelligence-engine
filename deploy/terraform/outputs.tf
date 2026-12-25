output "artifact_registry_url" {
  description = "Docker repository base URL in Artifact Registry."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.containers.repository_id}"
}

output "api_service_url" {
  description = "Cloud Run URL for convintel-api."
  value       = google_cloud_run_v2_service.api.uri
}

output "worker_service_url" {
  description = "Private Cloud Run URL for convintel-worker (OIDC audience for Cloud Tasks)."
  value       = var.enable_async_worker ? google_cloud_run_v2_service.worker[0].uri : null
}

output "cloud_tasks_queue_path" {
  description = "Full Cloud Tasks queue resource path."
  value       = var.enable_async_worker ? google_cloud_tasks_queue.ingest[0].id : null
}

output "cloud_sql_connection_name" {
  description = "Cloud SQL Auth Proxy connection name (mounted under /cloudsql/)."
  value       = local.enable_database ? google_sql_database_instance.postgres[0].connection_name : null
}

output "deployer_service_account_email" {
  description = "Service account impersonated by GitHub Actions via WIF."
  value       = google_service_account.deployer.email
}

output "workload_identity_provider" {
  description = "Full Workload Identity Provider resource name for GitHub Actions."
  value       = google_iam_workload_identity_pool_provider.github.name
}
