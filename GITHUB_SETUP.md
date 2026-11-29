# GitHub setup

## Current state

- This is a new monorepo directory. None of the three original module roots had
  Git metadata, so there were no histories or remotes to retain.
- The local repository is prepared only after the file audit; no remote is
  configured and nothing has been pushed.
- No repository-wide license is granted yet. See `LICENSE` and
  `GITHUB_PREPARE_REPORT.md`.
- Confirm repository ownership, component licensing, dataset/model terms, and
  demo consent before public publication.

## After approval and remote confirmation

After the maintainers confirm ownership, licensing, consent, and publication
approval, review `git status`, the source-copy manifest, and the passing audit
report. Stage and inspect the exact snapshot before committing and publishing:

```powershell
git status --short
git diff --check
git add -A
git diff --cached --check
git status --short
git commit -m "Prepare ASA M2 M3 M4 monorepo"
git remote add origin <CONFIRMED_REMOTE_URL>
git push -u origin main
```

The remote URL and publication approval have not been provided, so no remote
command has been run.
