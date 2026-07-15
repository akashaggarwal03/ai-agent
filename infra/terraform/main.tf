terraform {
  required_version = ">= 1.6.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.0"
    }
  }
}

variable "project_id" {
  description = "Google Cloud project id."
  type        = string
}

variable "region" {
  description = "Default deployment region."
  type        = string
  default     = "us-central1"
}

provider "google" {
  project = var.project_id
  region  = var.region
}

resource "google_service_account" "content_agent" {
  account_id   = "content-agent-runtime"
  display_name = "Content Agent Runtime"
}

resource "google_secret_manager_secret" "google_api_key" {
  secret_id = "content-agent-google-api-key"

  replication {
    auto {}
  }
}

resource "google_secret_manager_secret_iam_member" "runtime_secret_access" {
  secret_id = google_secret_manager_secret.google_api_key.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.content_agent.email}"
}

output "runtime_service_account" {
  description = "Service account that should run the agent workload."
  value       = google_service_account.content_agent.email
}

output "google_api_key_secret" {
  description = "Secret Manager resource for GOOGLE_API_KEY injection."
  value       = google_secret_manager_secret.google_api_key.id
}
