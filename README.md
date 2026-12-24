# DiffGuard

### AI-Powered Code Review & Automated Bug Fixing

**Review the change. Verify the fix.**

DiffGuard is an AI-powered GitHub Action that reviews pull requests, identifies potential software defects, and attempts to fix them automatically.

It combines AI code analysis with an autonomous coding agent, deterministic validation, automated testing, and independent verification to help developers improve code quality without sacrificing control over their repositories.

---

## Overview

Code reviews are essential to software quality, but manually identifying bugs, security issues, and reliability problems in every pull request takes time.

DiffGuard automates part of this process.

When a pull request is opened or updated, DiffGuard analyzes the proposed changes, generates structured findings, and publishes review feedback directly to GitHub.

When automatic fixing is enabled, DiffGuard can also attempt to resolve eligible findings, validate the resulting patch, run the project's tests, and independently verify the proposed changes before attempting to commit and push them.

**The goal is not simply to generate code. It is to validate changes before they reach your repository.**

## Key Features

### AI Code Review

- Analyze pull request changes.
- Identify potential correctness issues.
- Detect security and reliability concerns.
- Perform multi-pass code analysis.
- Generate structured findings.
- Validate findings before publication.
- Publish review feedback on GitHub.

### Autonomous Auto-Fix

- Use an AI coding agent to investigate reported findings.
- Read and modify relevant repository files.
- Generate targeted code changes.
- Validate modified files and patches.
- Execute configurable test commands.
- Perform independent verification.
- Commit and push changes only after validation succeeds.

### Safety and Validation

DiffGuard uses deterministic safeguards around AI-generated modifications.

- Same-repository pull request restrictions.
- Pull request head SHA validation.
- Allowed-path enforcement.
- Path traversal protection.
- Symlink restrictions.
- Git metadata protection.
- Bounded patch size and changed-line limits.
- Safe Git staging.
- Automatic rollback after unsuccessful attempts.
- Configurable retry limits.
- No force pushes.

AI-generated code is treated as untrusted until it passes the validation pipeline.

---

## Architecture

DiffGuard separates AI reasoning from deterministic repository controls.

```mermaid
flowchart TD
    A[GitHub Pull Request] --> B[GitHub Actions]
    B --> C[DiffGuard Reviewer]
    C --> D[Multi-Pass AI Analysis]
    D --> E[Finding Validation]
    E --> F[GitHub Review Comments]
    E --> G{Auto-Fix Enabled?}
    G -->|No| H[Review Complete]
    G -->|Yes| I[Auto-Fix Controller]
    I --> J[DeepAgents Coding Agent]
    J --> K[Isolated Workspace]
    K --> L[Patch Validation]
    L --> M[Automated Tests]
    M --> N[Independent Verification]
    N --> O{All Checks Passed?}
    O -->|Yes| P[Commit and Push]
    O -->|No| Q[Rollback]
```

### Main Components

| Component | Responsibility |
|---|---|
| `action.yml` | GitHub Action configuration and inputs |
| `review.py` | Review execution and GitHub coordination |
| `llm_review.py` | AI review passes and structured finding validation |
| `autofix_contract.py` | Validation of findings passed to Auto-Fix |
| `fixer.py` | Auto-Fix orchestration, workspace validation, tests, verification, and Git operations |
| `tests/` | Regression and unit tests |

### Technology Stack

- **Python 3.12** — GitHub Action runtime.
- **NVIDIA Nemotron** — AI model used for code analysis and fixing.
- **DeepAgents** — Autonomous coding-agent orchestration.
- **LangChain** — Model integration.
- **LangGraph** — Agent execution infrastructure.
- **GitHub Actions** — Workflow automation.
- **Git** — Repository change management.

---

## Getting Started

### 1. Requirements

Before using DiffGuard, you need:

- A GitHub repository.
- A GitHub Actions workflow.
- An NVIDIA API key.
- A test command for your project if you want automated test verification.

NVIDIA API access:

https://build.nvidia.com/

### 2. Configure your NVIDIA API key

Create a repository secret:

1. Open your GitHub repository.
2. Navigate to **Settings**.
3. Open **Secrets and variables → Actions**.
4. Select **New repository secret**.
5. Set the name to:

```text
NVIDIA_API_KEY
```

6. Paste your NVIDIA API key.

Never commit API keys directly into your repository.

### 3. Configure the GitHub Actions workflow

Create:

```text
.github/workflows/diffguard.yml
```

Example configuration:

```yaml
name: DiffGuard

on:
  pull_request:
    types: [opened, synchronize, reopened]

permissions:
  contents: write
  pull-requests: write

jobs:
  diffguard:
    runs-on: ubuntu-latest

    steps:
      - name: Run DiffGuard
        uses: Oussamagrimida/AI-Code-reviewer-Github-Action@main

        with:
          nvidia-api-key: ${{ secrets.NVIDIA_API_KEY }}
          github-token: ${{ github.token }}

          enable-autofix: true

          test-command: '["python", "-m", "pytest", "-q"]'

          allow-unverified-push: false
          max-fix-attempts: 2
```

Replace the test command with the command appropriate for your project.

For example:

**Python**

```json
["python", "-m", "pytest", "-q"]
```

**Node.js**

```json
["npm", "test"]
```

**PHP**

```json
["php", "bin/phpunit"]
```

The test command must be provided as a JSON argument array, not a shell command string.

For production workflows, consider pinning the Action to a reviewed release or commit SHA instead of using `@main`.

---

## Configuration

DiffGuard exposes the following Action inputs:

| Input | Required | Default | Description |
|---|---|---|---|
| `nvidia-api-key` | Yes | — | NVIDIA API key |
| `github-token` | No | `${{ github.token }}` | GitHub authentication token |
| `enable-autofix` | No | `false` | Enable automatic fixing |
| `test-command` | No | — | JSON argv test command |
| `allow-unverified-push` | No | `false` | Allow pushing without successful independent verification |
| `max-fix-attempts` | No | `2` | Maximum configured fix attempts |
| `diffguard-url` | No | — | Optional DiffGuard SaaS base URL. Reporting stays off when empty. |
| `diffguard-token` | No | — | Optional DiffGuard repository credential (`dgac_<id>.<secret>`). Store it in GitHub Secrets. |

### Optional: report results to DiffGuard SaaS

DiffGuard SaaS can store your review results, findings and workflow status. This
reporting is optional. Without the two inputs below, the Action behaves exactly
as before.

1. In DiffGuard, open the connected repository and create an Action credential.
   Copy the `dgac_<id>.<secret>` value into a repository secret named
   `DIFFGUARD_ACTION_TOKEN`. The secret is shown only once in your browser;
   DiffGuard stores only an encrypted copy server-side.
2. Add the base URL and token to your workflow:

```yaml
      - name: Run DiffGuard
        uses: Oussamagrimida/AI-Code-reviewer-Github-Action@main
        with:
          nvidia-api-key: ${{ secrets.NVIDIA_API_KEY }}
          diffguard-url: https://your-diffguard-domain.example
          diffguard-token: ${{ secrets.DIFFGUARD_ACTION_TOKEN }}
```

Results are signed with HMAC-SHA256 and include a timestamp and a delivery id.
The credential is scoped to one repository. The secret part is never sent in
the request or printed in the log; the public key id travels in
`X-DiffGuard-Key-Id`. If the credential is revoked, rotated, or used for a
different repository, the result is rejected and the Action reports the
failure. When Auto-Fix runs, lifecycle snapshots (eligibility, attempts,
changed files, commits, test results, rollback status and independent
verification status) are sent to the signed Auto-Fix endpoint and included in
the final review result as a fallback. A commit without independent
verification is reported as unverified, never as a verified fix.

### Recommended configuration

For safer operation:

- Keep `allow-unverified-push` disabled.
- Configure a meaningful test command.
- Use the minimum required GitHub permissions.
- Store credentials in GitHub Secrets.
- Review the proposed changes and workflow permissions.

Automatic fixing should be enabled only when you understand the repository's testing and permission requirements.

---

## How Auto-Fix Works

DiffGuard does not directly trust the coding agent's output.

The Auto-Fix pipeline follows several validation stages:

**1. Finding intake**

Validated reviewer findings are passed to the Auto-Fix controller.

**2. Agent initialization**

DeepAgents initializes the coding agent with the configured NVIDIA model and filesystem backend.

**3. Code modification**

The agent investigates relevant files and attempts targeted corrections.

**4. Workspace validation**

DiffGuard checks the resulting workspace changes independently of the agent.

**5. Patch validation**

The controller checks modified paths and patch restrictions before proceeding.

**6. Automated testing**

The configured test command is executed.

**7. Independent verification**

A separate verification step evaluates whether the proposed changes address the reported problems.

**8. Git operations**

Only changes that satisfy the configured validation requirements proceed to commit and push.

**Failure handling**

When a stage fails, DiffGuard uses rollback and failure reporting to avoid publishing unvalidated changes.

---

## Benchmarking and Testing

DiffGuard includes automated tests and a synthetic benchmark designed to evaluate review and fixing behavior.

The benchmark introduces intentional defects across different software concerns, including:

- Concurrency and inventory management.
- Metrics calculations and edge cases.
- Order processing and filtering.
- Pagination and data updates.
- Resource management.
- Exception handling.

The benchmark evaluates two separate capabilities:

1. Whether the reviewer identifies meaningful defects.
2. Whether the Auto-Fixer produces corrections that satisfy regression tests and validation requirements.

Passing unit tests does not automatically guarantee successful end-to-end operation. Real GitHub Actions runs are also important for validating the complete workflow.

---

## Project Structure

```text
.
├── action.yml
├── review.py
├── llm_review.py
├── fixer.py
├── autofix_contract.py
├── requirements.txt
├── requirements-autofix.txt
├── tests/
│   ├── test_review.py
│   ├── test_llm_review.py
│   ├── test_fixer.py
│   └── test_fixer_recursion.py
├── README.md
└── LICENSE
```

Additional project modules and tests may be present in the repository.

---

## Security Considerations

AI-generated code changes require careful validation.

DiffGuard is designed with a layered approach:

- The AI agent proposes changes.
- The controller validates repository permissions and file paths.
- Patch validation checks the resulting modifications.
- Automated tests evaluate project behavior.
- Independent verification provides another assessment.
- Git operations are controlled by the Auto-Fix pipeline.

No AI-generated change should be considered automatically safe simply because the model produced it.

Always review repository permissions, workflow configuration, and proposed changes before using automatic fixing on important projects.

---

## Roadmap

The long-term direction for DiffGuard includes:

- Improving multi-pass code review accuracy.
- Reducing false positives.
- Improving autonomous fixing reliability.
- Better cross-file reasoning.
- More comprehensive benchmark coverage.
- Stronger agent execution diagnostics.
- Improved developer documentation.
- A standalone SaaS platform for managing reviews, fixes, and project integrations.

---

## Contributing

Contributions, bug reports, and suggestions are welcome.

If you want to contribute:

1. Fork the repository.
2. Create a feature branch.
3. Implement your changes.
4. Add or update relevant tests.
5. Run the test suite.
6. Open a pull request describing your changes.

Please include reproducible steps when reporting bugs.

---

## License

DiffGuard is licensed under the MIT License.

See the [LICENSE](LICENSE) file for the full license text.

---

## Author

**Oussama Grimida**

---

**DiffGuard — Review the change. Verify the fix.**