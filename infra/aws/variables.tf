variable "region" {
  type    = string
  default = "ap-south-1"
}

variable "project" {
  type    = string
  default = "sentiment"
}

variable "media_bucket" {
  type    = string
  default = "multimodal-sentiment-media"
}

variable "github_repo" {
  description = "owner/repo allowed to deploy"
  type        = string
}
