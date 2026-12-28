# Contributing to DiffGuard AI Code Reviewer

Thank you for your interest in contributing to **DiffGuard AI Code Reviewer**.

## Development Setup

1. Clone the repository and create a Python 3.12+ virtual environment:

   ```bash
   python -m venv .venv
   # Linux/macOS:
   source .venv/bin/activate
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   ```

2. Install runtime and test dependencies:

   ```bash
   pip install -r requirements.txt -r requirements-dev.txt
   ```

   If you are working on `fixer.py`, also install Auto-Fix dependencies:

   ```bash
   pip install -r requirements-autofix.txt
   ```

## Running Tests

Run the offline unit and regression test suite (uses mocked NVIDIA and GitHub responses):

```bash
python -m pytest -q
```

Verify formatting and trailing whitespace:

```bash
git diff --check
```

Do not commit real API keys or run `@pytest.mark.live` tests in CI.

## Pull Request Guidelines

- Keep changes focused and minimal; preserve existing safety checks in `llm_review.py`, `autofix_contract.py`, `fixer.py`, and `diffguard_report.py`.
- Add or update regression tests in `tests/` for any bug fix or behavior change.
- Ensure `action.yml` inputs and `README.md` documentation stay in sync.
- Never weaken path validation, patch limits, rollback handling, or secret redaction to make a test pass.
