
variable "subscription_id" {
  description = "Azure subscription ID"
  type        = string
  sensitive   = true
}

variable "location" {
  description = "Azure deployment region"
  type        = string
  default     = "centralindia"
}

variable "resource_group_name" {
  description = "Azure resource group name"
  type        = string
  default     = "rg-mlops-lifecycle"
}

variable "project_name" {
  description = "Project identifier"
  type        = string
  default     = "azure-mlops-lifecycle"
}

variable "environment" {
  description = "Deployment environment"
  type        = string
  default     = "dev"
}

variable "image_tag" {
  description = "Docker image tag to deploy"
  type        = string
  default     = "v2"
}

