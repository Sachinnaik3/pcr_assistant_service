variable "project_id" {
  description = "The GCP project ID hosting PCR Assistant."
  type        = string
  default     = "churn-intelligence"
}

variable "region" {
  description = "Primary GCP region for Cloud Run, GCS, and Artifact Registry."
  type        = string
  default     = "asia-south1"
}
