# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in **DiffGuard AI Code Reviewer**, please **do not** open a public GitHub issue.

Instead, report it privately via GitHub Security Advisories for this repository (`https://github.com/Oussamagrimida/AI-Code-reviewer-Github-Action/security/advisories/new`) or contact the maintainer directly.

Please include:
- A clear description of the vulnerability and its potential impact.
- Minimal steps to reproduce (or a proof-of-concept).
- Any affected branch, commit SHA, or workflow configuration.

## Security Model & Scope

DiffGuard treats pull request diffs, PR metadata, LLM outputs, and repository test output as untrusted data:
- **Review mode** requires only `contents: read` and `pull-requests: write`.
- **Auto-Fix mode** is disabled by default, rejects fork pull requests, isolates edits to an authorized temporary workspace, enforces path/patch limits, and requires test + independent verification before committing without `--force`.
- **Optional DiffGuard SaaS reporting** uses repository-scoped HMAC-SHA256 credentials (`dgac_<id>.<secret>`) with timestamp and delivery ID replay protection; secrets are never transmitted or logged.

## Secret Rotation

If you believe an `NVIDIA_API_KEY`, `GITHUB_TOKEN`, or `DIFFGUARD_ACTION_TOKEN` was exposed in workflow logs or committed to a repository, revoke and rotate it immediately in NVIDIA Build, GitHub Settings, or DiffGuard SaaS.
