# GitHub setup

## Current state

- This is a new monorepo directory. None of the three original module roots had
  Git metadata, so there were no histories or remotes to retain.
- The local branch `asa-platform-monorepo` tracks the user-approved remote
  branch in `phongisnoob/ASA`. Its initial monorepo commit is pushed; the
  existing `main` branch was left unchanged.
- No repository-wide license is granted yet. See `LICENSE` and
  `GITHUB_PREPARE_REPORT.md`.
- Confirm repository ownership, component licensing, dataset/model terms, and
  demo consent before public publication.

## Before merging or making a release

Resolve authorship, component licensing, dataset/model terms, and demo consent
before merging this branch or making a release. For later branch updates, review
the source-copy manifest and audit report, then stage and inspect the snapshot:

```powershell
git status --short
git diff --check
git add -A
git diff --cached --check
git status --short
git commit -m "Describe the reviewed update"
git push
```

The current destination is the public repository `phongisnoob/ASA`, branch
`asa-platform-monorepo`. The project has no repository-wide license grant; a
public branch does not grant redistribution rights.
