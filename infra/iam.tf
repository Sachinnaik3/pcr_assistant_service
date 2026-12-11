# ==============================================================================
# 1. ADOPT EXISTING SECRET CONTAINERS INTO TERRAFORM STATE
#    (Only manages the secret names/metadata — secret values stay untouched in GCP)
# ==============================================================================

import {
  to = google_secret_manager_secret.google_api_key
  id = "projects/churn-intelligence/secrets/GOOGLE_API_KEY"
}

import {
  to = google_secret_manager_secret.qdrant_api_key
  id = "projects/churn-intelligence/secrets/QDRANT_API_KEY"
}

import {
  to = google_secret_manager_secret.app_api_key
  id = "projects/churn-intelligence/secrets/APP_API_KEY"
}

resource "google_secret_manager_secret" "langfuse_public_key" {
  secret_id = "LANGFUSE_PUBLIC_KEY"

  replication {
    auto {}
  }
}

resource "google_secret_manager_secret" "langfuse_secret_key" {
  secret_id = "LANGFUSE_SECRET_KEY"

  replication {
    auto {}
  }
}


# ==============================================================================
# 2. SECRET MANAGER CONTAINERS (No Secret Values Stored Here!)
# ==============================================================================

resource "google_secret_manager_secret" "google_api_key" {
  secret_id = "GOOGLE_API_KEY"

  replication {
    auto {}
  }
}

resource "google_secret_manager_secret" "qdrant_api_key" {
  secret_id = "QDRANT_API_KEY"

  replication {
    auto {}
  }
}

resource "google_secret_manager_secret" "app_api_key" {
  secret_id = "APP_API_KEY"

  replication {
    auto {}
  }
}

# ==============================================================================
# 3. IAM PERMISSIONS FOR CLOUD RUN & GITHUB ACTIONS SERVICE ACCOUNT
# ==============================================================================

# Look up your GCP project metadata automatically (gives us project_number)
data "google_project" "current" {
  project_id = var.project_id
}

locals {
  runtime_sa = "serviceAccount:${data.google_project.current.number}-compute@developer.gserviceaccount.com"
}

# Allow Cloud Run containers to read secrets at startup
resource "google_project_iam_member" "secret_accessor" {
  project = var.project_id
  role    = "roles/secretmanager.secretAccessor"
  member  = local.runtime_sa
}

# Allow Cloud Run containers to read/write extracted images in Production GCS
resource "google_storage_bucket_iam_member" "prod_bucket_admin" {
  bucket = google_storage_bucket.prod_data.name
  role   = "roles/storage.objectAdmin"
  member = local.runtime_sa
}

# Allow Cloud Run containers to read/write extracted images in Staging GCS
resource "google_storage_bucket_iam_member" "staging_bucket_admin" {
  bucket = google_storage_bucket.staging_data.name
  role   = "roles/storage.objectAdmin"
  member = local.runtime_sa
}
