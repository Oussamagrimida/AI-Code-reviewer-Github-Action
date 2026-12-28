# DiffGuard AI Code Reviewer

**Review the change. Verify the fix.**

[![Unit Tests](https://github.com/Oussamagrimida/AI-Code-reviewer-Github-Action/actions/workflows/unit-tests.yml/badge.svg)](https://github.com/Oussamagrimida/AI-Code-reviewer-Github-Action/actions/workflows/unit-tests.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/release/python-3120/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

An AI-powered GitHub Action for pull-request code review, controlled automated fixes, and independent verification.

DiffGuard runs directly inside your GitHub Actions workflow using NVIDIA NIM (`nvidia/nemotron-3.5-super-vl-120b-a12b` by default, configurable via `NVIDIA_MODEL`). Unlike unconstrained coding bots, Auto-Fix is **disabled by default** and treats every AI-generated change as untrusted until it passes path authorization, bounded patch limits, your repository's test command, and a separate independent verification step before committing.

> **Standalone by default:** You do **not** need a DiffGuard SaaS account to run this Action. Review and Auto-Fix operate completely inside GitHub Actions using your own `NVIDIA_API_KEY` and `GITHUB_TOKEN`. Optional integration with [DiffGuard SaaS](https://diffguard.oussamagrimida1970.workers.dev) is documented separately below.

---

## Key Capabilities

### Multi-Pass Pull Request Review
- **Pass 1 — Structural analysis (0 API calls):** Parses changed Python files with `ast` (functions, line ranges, classes, imports, calls) and detects cross-file relationships.
- **Pass 2 & Pass 3 — Correctness and Security/Reliability:** Analyzes diff hunks annotated with explicit `[added L<n>]`, `[removed L<n>]`, and `[ctx L<n>]` line markers, supporting both added-line (`RIGHT`) and deletion-only (`LEFT`) regressions.
- **Pass 4 — Conditional cross-file analysis:** Runs only when multi-file relationships are detected.
- **Pass 5 — Synthesis and deterministic validation:** Semantic deduplication, confidence filtering, strict JSON schema validation, and exact diff-line anchoring before posting GitHub inline comments (with summary fallback if GitHub rejects an inline anchor).

### Controlled Auto-Fix
- Runs only when `enable-autofix: 'true'` and eligible findings exist.
- Isolates the DeepAgents coding agent inside a temporary workspace containing **only** authorized changed files.
- Enforces path restrictions (blocking `.git/`, `.github/`, symlinks, and path traversal), patch size limits (200 changed lines / 64 KB), and bounded execution steps (32 graph transitions, loop circuit-breaker).
- Requires test execution (or Mode 2 syntax checks with explicit opt-in) and independent LLM verification before committing and pushing without `--force`.

### Optional DiffGuard SaaS Reporting
- Sends HMAC-SHA256 signed review and Auto-Fix lifecycle snapshots to [DiffGuard SaaS](https://diffguard.oussamagrimida1970.workers.dev) when `diffguard-url` and `diffguard-token` are provided.
- Completely disabled when those two optional inputs are left empty.

---

## How It Works

```mermaid
flowchart TD
    A[Pull Request Event] --> B[review.py]
    B --> C[llm_review.py: Multi-Pass Analysis]
    C --> D[Strict Schema & Diff-Line Validation]
    D --> E[GitHub PR Review & Inline Comments]
    D --> F[autofix_contract.py: Eligibility Filter]
    F -->|enable-autofix != true or no eligible bugs| G[Done]
    F -->|eligible bugs & same-repo PR| H[fixer.py: Isolated Temp Workspace]
    H --> I[DeepAgents Coding Agent]
    I --> J[Path & Patch Size Checks]
    J --> K[Test Command or Mode 2 Syntax Check]
    K -->|Fail| L[Rollback & Retry up to max-fix-attempts]
    K -->|Pass| M[Independent Verification]
    M -->|Reject| L
    M -->|Verified| N[Re-check PR Head SHA & Push Commit]
    E -.->|Optional HMAC-signed report| O[report.py -> DiffGuard SaaS]
    N -.->|Optional HMAC-signed lifecycle| O
```

**Architecture separation:**
1. **GitHub Action (this repository):** Performs AI code review, controlled Auto-Fix, test execution, and Git operations inside your GitHub Actions runner.
2. **DiffGuard SaaS ([diffguard.oussamagrimida1970.workers.dev](https://diffguard.oussamagrimida1970.workers.dev)):** Separate optional hosted workspace for receiving review results and tracking findings, fixes, and verification evidence.

---

## Getting Started

### Prerequisites
- A GitHub repository with GitHub Actions enabled.
- An NVIDIA API key from [build.nvidia.com](https://build.nvidia.com/), stored as a repository secret named `NVIDIA_API_KEY`.
- *(If enabling Auto-Fix)* A configured test command (defaults to `["python", "-m", "pytest", "-q"]`) and `contents: write` permission in your workflow.

### Important Pull Request & Fork Behavior
- **Review-only mode** needs only `contents: read` and `pull-requests: write`.
- **Auto-Fix mode** requires `contents: write` to push fix commits and **rejects fork pull requests** because it only pushes to same-repository branches where `GITHUB_TOKEN` has write access and repository secrets are available.
- Do **not** use `pull_request_target` as a workaround for fork restrictions; running untrusted fork code or AI-edited code with repository secrets and write permissions exposes credentials and the base repository.

---

## Complete GitHub Actions Examples

Pin production workflows to an immutable 40-character commit SHA rather than `@main`. The SHA below corresponds to the current `diffguard-phase2-phase3-integration` release:

### 1. Review-Only Mode (Minimal Permissions — Recommended Default)

```yaml
name: DiffGuard AI Review

on:
  pull_request:
    types: [opened, synchronize, reopened]

permissions:
  contents: read
  pull-requests: write

jobs:
  review:
    runs-on: ubuntu-latest
    steps:
      - name: Run DiffGuard AI Code Reviewer
        uses: Oussamagrimida/AI-Code-reviewer-Github-Action@1a2c982763bab1f1c891493db7d99e307e67c8e5 # diffguard-phase2-phase3-integration
        with:
          nvidia-api-key: ${{ secrets.NVIDIA_API_KEY }}
          github-token: ${{ secrets.GITHUB_TOKEN }}
```

### 2. Review + Controlled Auto-Fix (Same-Repository PRs)

```yaml
name: DiffGuard AI Review and Auto-Fix

on:
  pull_request:
    types: [opened, synchronize, reopened]

permissions:
  contents: write
  pull-requests: write

jobs:
  review-and-fix:
    runs-on: ubuntu-latest
    if: github.event.pull_request.head.repo.full_name == github.repository
    steps:
      - name: Checkout repository
        uses: actions/checkout@11d5960a326750d5838078e36cf38b85af677262 # v4.4.0
        with:
          ref: ${{ github.event.pull_request.head.ref }}

      - name: Run DiffGuard AI Code Reviewer
        uses: Oussamagrimida/AI-Code-reviewer-Github-Action@1a2c982763bab1f1c891493db7d99e307e67c8e5 # diffguard-phase2-phase3-integration
        with:
          nvidia-api-key: ${{ secrets.NVIDIA_API_KEY }}
          github-token: ${{ secrets.GITHUB_TOKEN }}
          enable-autofix: 'true'
          test-command: '["python", "-m", "pytest", "-q"]'
          allow-unverified-push: 'false'
          max-fix-attempts: '3'
          # Optional DiffGuard SaaS reporting (omit if using standalone):
          # diffguard-url: https://diffguard.oussamagrimida1970.workers.dev
          # diffguard-token: ${{ secrets.DIFFGUARD_ACTION_TOKEN }}
```

> **Note:** `actions/checkout` is required before the Action when `enable-autofix: 'true'` because `fixer.py` validates, tests, and commits changes in `${{ github.workspace }}`. For non-Python projects, replace `test-command` with a JSON argv array such as `'["npm", "test"]'` or `'["php", "bin/phpunit"]'` (no shell parsing is used).

---

## Configuration Reference

Inputs are defined authoritatively in [`action.yml`](action.yml):

| Input | Required | Default | Description |
|---|---|---|---|
| `nvidia-api-key` | Yes | — | NVIDIA API key used to call `nvidia/nemotron-3.5-super-vl-120b-a12b` (or `NVIDIA_MODEL`). |
| `github-token` | No | `${{ github.token }}` | GitHub token used to read PR metadata, post reviews, and push verified Auto-Fix commits. |
| `enable-autofix` | No | `'false'` | Set `'true'` to attempt automated fixes on eligible findings (same-repository PRs only). |
| `test-command` | No | `'["python", "-m", "pytest", "-q"]'` | Trusted JSON argv array executed without a shell (`shell=False`). Pass `''` to use Mode 2 basic syntax validation. |
| `allow-unverified-push` | No | `'false'` | When `test-command` is empty (Mode 2), allows committing/pushing after syntax checks and independent verification. Never bypasses configured tests. |
| `max-fix-attempts` | No | `'3'` | Maximum fix-and-test attempts (`1`–`5`). |
| `diffguard-url` | No | `''` | *(Integration branch)* Optional DiffGuard SaaS base URL. Reporting stays disabled when empty. |
| `diffguard-token` | No | `''` | *(Integration branch)* Optional repository-scoped credential (`dgac_<id>.<secret>`) stored in `DIFFGUARD_ACTION_TOKEN`. |

> **Branch note:** `diffguard-url` and `diffguard-token` are available on `diffguard-phase2-phase3-integration` and are not yet included on `main`.

---

## Optional DiffGuard SaaS Integration

Hosted workspace: **[https://diffguard.oussamagrimida1970.workers.dev](https://diffguard.oussamagrimida1970.workers.dev)**

DiffGuard SaaS is completely optional. When `diffguard-url` or `diffguard-token` is omitted, no external reporting calls are made.

1. Sign in to DiffGuard SaaS and connect your GitHub repository.
2. Generate a repository-scoped Action credential (`dgac_<id>.<secret>`). The secret is revealed once in your browser; DiffGuard does **not** store your `NVIDIA_API_KEY` (your `NVIDIA_API_KEY` remains solely in your repository's GitHub Secrets).
3. Save the credential in your repository's GitHub Secrets as `DIFFGUARD_ACTION_TOKEN`.
4. Pass `diffguard-url` and `diffguard-token` to the Action:

```yaml
          diffguard-url: https://diffguard.oussamagrimida1970.workers.dev
          diffguard-token: ${{ secrets.DIFFGUARD_ACTION_TOKEN }}
```

**Security properties of reporting (`diffguard_report.py`):**
- Every payload is signed with **HMAC-SHA256** using the secret portion of `dgac_<id>.<secret>` and includes a timestamp and unique delivery ID for **replay protection**.
- Only the public key identifier is sent in `X-DiffGuard-Key-Id`; the secret is never transmitted in requests or written to logs.
- Credentials are scoped to a single repository; mismatched, rotated, or revoked credentials are rejected.

---

## Auto-Fix Validation Lifecycle

1. **Finding contract & eligibility (`autofix_contract.py`):** Only validated findings with `confidence >= 0.80`, fixable categories (`correctness`, `security`, `concurrency`, `performance`, `resource_management`, `error_handling`, `edge_case`), severity `critical`/`high`/`medium`, authorized paths, and an existing regular file target are forwarded.
2. **Pre-flight repository checks (`fixer.py`):** Verifies same-repository PR, open/non-draft state, PR head SHA matching local `HEAD`, clean worktree, and sanitized Git auth config.
3. **Isolated agent execution:** Copies only authorized files into a temporary directory (`FilesystemBackend(virtual_mode=True)`), strips `NVIDIA_API_KEY` and `GITHUB_TOKEN` from `os.environ` before running the agent, and enforces a 32-transition graph step limit and consecutive-error circuit breaker.
4. **Scope & patch validation:** Rejects any modification outside `allowed_paths`, symlinks, `.git`/`.github` changes, or diffs exceeding 200 lines / 64 KB.
5. **Testing (Mode 1 vs Mode 2):**
   - **Mode 1 (`test-command` set):** Runs the JSON argv command directly (`shell=False`, isolated temp environment, Linux `prctl` dumpable isolation) and requires exit code `0`.
   - **Mode 2 (`test-command` empty):** Runs deterministic syntax validation (Python `compile`, JSON `json.load`, `node --check`, `php -l`) and does **not** push unless `allow-unverified-push: 'true'`.
6. **Independent verification:** Passing unit tests alone does **not** authorize a push. A separate LLM verification call (`verify_fixes`) inspects the original code, updated code, and patch to verify that every finding is resolved (`confidence >= 0.80`) without regressions.
7. **Commit, push, or rollback:** Re-verifies PR head SHA, stages and commits safely, and pushes without `--force`. Any failure rolls back the working tree and posts a sanitized PR comment (explicitly flagging uncertain push outcomes if a push disconnects mid-flight).

---

## Security Model and Limitations

- **Secrets handling:** `NVIDIA_API_KEY` and `GITHUB_TOKEN` are popped from `os.environ` before agent invocation and test execution, and test/exception logs redact bearer headers, credentialed URLs, credential assignments, and known token prefixes (`github_pat_`, `ghp_`, `nvapi-`, `dgac_`).
- **Untrusted inputs:** PR diffs, filenames, LLM outputs, and test logs are treated as untrusted data; GitHub Actions workflow command prefixes (`::`) and control characters are neutralized in diagnostic logs.
- **Limitations:**
  - AI review and Auto-Fix are probabilistic and **do not guarantee** finding every defect or producing a safe fix. Human code review remains required.
  - Same-repository PRs only for Auto-Fix; fork PRs are intentionally blocked.
  - `test-command` executes repository code inside the runner; Mode 1 test isolation requires Linux (`ubuntu-latest`).

---

## Testing and Benchmarking

Run the unit and regression test suite locally (mocked GitHub and NVIDIA HTTP responses; no API credits spent):

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q
```

To run the optional live NVIDIA integration test (requires `NVIDIA_API_KEY` in your environment):

```bash
python -m pytest tests/test_local_integration.py -m live -v
```

---

## Project Structure

```text
.
├── action.yml                    # GitHub Action input contract & composite steps
├── review.py                     # PR diff intake, GitHub review posting & outputs
├── llm_review.py                 # Multi-pass AI review engine & strict schema validation
├── autofix_contract.py           # Finding eligibility filter & signed contract
├── fixer.py                      # Sandboxed DeepAgents Auto-Fix controller & Git safety
├── diffguard_report.py           # Optional HMAC-SHA256 signed DiffGuard SaaS reporting
├── report.py                     # CLI entrypoint for DiffGuard SaaS reporting steps
├── requirements.txt              # Review & reporting runtime dependencies
├── requirements-autofix.txt      # Auto-Fix runtime dependencies (DeepAgents, LangChain)
├── requirements-dev.txt          # Development & test dependencies (pytest)
├── tests/                        # Unit, benchmark, contract, and integration tests
└── .github/workflows/            # CI unit tests & self-test review workflow
```

---

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md), follow our [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and report security vulnerabilities privately as described in [SECURITY.md](SECURITY.md).

---

## License

Licensed under the [MIT License](LICENSE). Copyright (c) 2026 OussamaGrimida.
