terraform {
  required_version = ">= 1.9, < 2.0"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 6.14"
    }
  }

  # Decision D10: configure a pre-created versioned GCS bucket before running `terraform init`:
  #   terraform init -backend-config="bucket=<project>-tfstate" -backend-config="prefix=convintel/prod"
  # Never commit `.tfstate` files.
  backend "gcs" {}
}

provider "google" {
  project = var.project_id
  region  = var.region
}
