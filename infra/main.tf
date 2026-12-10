# ==============================================================================
# 1. ADOPT EXISTING GCP RESOURCES INTO TERRAFORM STATE (Safe One-Time Link)
# ==============================================================================

import {
  to = google_storage_bucket.prod_data
  id = "churn-intelligence/churn-intelligence-pcr-assistant-data"
}

import {
  to = google_storage_bucket.staging_data
  id = "churn-intelligence/churn-intelligence-pcr-assistant-staging"
}

import {
  to = google_artifact_registry_repository.docker_repo
  id = "projects/churn-intelligence/locations/asia-south1/repositories/pcr-assistant"
}

# ==============================================================================
# 2. GCS BUCKETS (Production & Staging Storage)
# ==============================================================================

resource "google_storage_bucket" "prod_data" {
  name                        = "${var.project_id}-pcr-assistant-data"
  location                    = var.region
  uniform_bucket_level_access = true
  force_destroy               = false

  lifecycle {
    prevent_destroy = true
  }
}

resource "google_storage_bucket" "staging_data" {
  name                        = "${var.project_id}-pcr-assistant-staging"
  location                    = var.region
  uniform_bucket_level_access = true
  force_destroy               = false
}

# ==============================================================================
# 3. ARTIFACT REGISTRY (Docker Repository + Cost-Saving Cleanup Policy)
# ==============================================================================

resource "google_artifact_registry_repository" "docker_repo" {
  location      = var.region
  repository_id = "pcr-assistant"
  description   = "PCR Assistant API images"
  format        = "DOCKER"

  cleanup_policies {
    id     = "keep-latest-10-images"
    action = "KEEP"

    most_recent_versions {
      keep_count = 10
    }
  }
}
