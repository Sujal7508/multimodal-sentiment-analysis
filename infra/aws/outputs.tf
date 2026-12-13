output "cluster_name" { value = module.eks.cluster_name }
output "ecr_urls" { value = { for k, r in aws_ecr_repository.repos : k => r.repository_url } }
output "github_actions_role_arn" { value = aws_iam_role.github_actions.arn }
output "backend_irsa_role_arn" { value = module.backend_irsa.iam_role_arn }
