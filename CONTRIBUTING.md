# Contributing

## Branching (Git Flow lite)
- `main`: always deployable; every merge deploys to EKS via `cd.yml`.
- `develop`: integration branch.
- `feature/<issue>-<slug>`, `fix/<issue>-<slug>`: branch off `develop`, open a PR back into it.
- Releases: tag `vX.Y.Z` on `main` → `release.yml` publishes notes.

## Commits
[Conventional Commits](https://www.conventionalcommits.org/), enforced by a pre-commit hook:
`feat(api): add audio endpoint`, `fix(fusion): renormalise weights`, `ci: cache pip`.

## Workflow
```bash
pre-commit install --hook-type pre-commit --hook-type commit-msg
git switch -c feature/42-audio-upload develop
# ...work...
git rebase -i develop          # squash fixups before review
git push -u origin HEAD
gh pr create --base develop --fill
```
PRs need one CODEOWNERS approval and green CI. Use **squash merge**; keep history linear.
Use `git bisect` with `pytest` to find regressions; `git cherry-pick` hotfixes from `main` into `develop`.
