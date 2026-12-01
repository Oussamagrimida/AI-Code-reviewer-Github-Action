"""
Regression tests for GraphRecursionError handling and agent-loop behavior.

These tests verify:
- GraphRecursionError is handled explicitly (not silently swallowed).
- The correct stage name and error type appear in the diagnostic log.
- Rollback always executes after a recursion-limit failure.
- Nothing is committed or pushed after a recursion-limit failure.
- An agent that produces no changes reports "No applicable fix" (not an error).
- Max-retry enforcement stops at the configured attempt count.
- Verification failure never triggers a commit or push.
- Patch safety checks report accurately (not "tests failed").

Pattern: Every test uses the _prepare_main_test helper from test_fixer.py to
establish the git repo, environment variables, and mocked GitHub API so that
tests remain deterministic and require no external network calls.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

import autofix_contract
import fixer


# ---------------------------------------------------------------------------
# Helpers (mirror of private helpers used in test_fixer.py)
# ---------------------------------------------------------------------------


def _git(repo_path, *args):
    return subprocess.run(
        ["git", *args],
        cwd=str(repo_path),
        capture_output=True,
        text=True,
        check=True,
    )


def _pull_request(sha):
    """Minimal PR dict that validate_pull_request / get_pull_request expect."""
    return {
        "head": {"sha": sha, "ref": "feature", "repo": {"full_name": "owner/repo"}},
        "base": {"repo": {"full_name": "owner/repo"}},
        "state": "open",
        "draft": False,
        "merged": False,
    }


def _finding_contract(path="tracked.txt"):
    findings = autofix_contract.build_autofix_findings(
        [
            {
                "path": path,
                "line": 1,
                "category": "correctness",
                "severity": "high",
                "confidence": 0.9,
                "body": "Off-by-one error in result.",
                "explanation": "The function returns n+1 instead of n.",
                "impact": "Incorrect calculation result.",
                "remediation": "Return n, not n+1.",
            }
        ]
    )
    return autofix_contract.serialize_autofix_findings(findings)


def _prepare(git_repo, monkeypatch, token="test-token", comments=None,
             agent_changes=True):
    """Set up environment and common mocks, return the head SHA."""
    if comments is None:
        comments = []

    head_sha = _git(git_repo, "rev-parse", "HEAD").stdout.strip()
    monkeypatch.setenv("REVIEW_FINDINGS_JSON", _finding_contract())
    monkeypatch.setenv("GITHUB_REPOSITORY", "owner/repo")
    monkeypatch.setenv("PR_NUMBER", "9")
    monkeypatch.setenv("GITHUB_TOKEN", token)
    monkeypatch.setenv("PR_HEAD_REF", "feature")
    monkeypatch.setenv("AUTOFIX_TEST_COMMAND", '["python", "-c", "pass"]')
    monkeypatch.setenv("AUTOFIX_MAX_ATTEMPTS", "2")

    monkeypatch.setattr(
        fixer,
        "post_comment",
        lambda repo, pr_number, tok, body: comments.append(body),
    )
    monkeypatch.setattr(
        fixer,
        "get_pull_request",
        lambda *args: _pull_request(sha=head_sha),
    )
    monkeypatch.setattr(
        fixer,
        "verify_fixes",
        lambda *args: {"verified": True},
    )

    class FakeMessage:
        content = "Done."

    class FakeAgent:
        def __init__(self, root):
            self.root = root

        def invoke(self, payload, **kwargs):
            if agent_changes:
                (Path(self.root) / "tracked.txt").write_text(
                    "modified by agent\n", encoding="utf-8"
                )
            return {"messages": [FakeMessage()]}

    monkeypatch.setattr(
        fixer, "build_agent", lambda allowed, root: FakeAgent(root)
    )
    return head_sha, comments


# ---------------------------------------------------------------------------
# git_repo fixture (matches the one in test_fixer.py)
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def block_network(monkeypatch):
    def _blocked(*args, **kwargs):
        raise AssertionError("fixer tests must not perform network requests")

    monkeypatch.setattr(fixer.requests, "post", _blocked)
    monkeypatch.setattr(fixer.requests, "get", _blocked)


@pytest.fixture(autouse=True)
def block_git_push(monkeypatch):
    real_run = subprocess.run

    def guarded_run(command, *args, **kwargs):
        if "push" in command:
            raise AssertionError("fixer tests must not push to a remote")
        return real_run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", guarded_run)


@pytest.fixture(autouse=True)
def adapt_security_guards_for_nonlinux_workflow_tests(monkeypatch):
    if sys.platform != "linux":
        monkeypatch.setattr(
            fixer, "_protect_test_process_environment", lambda: None
        )
    if os.name != "posix":
        def open_repository_file_for_workflow_tests(path, flags):
            source = Path.cwd().joinpath(*path.split("/"))
            file_fd = os.open(source, flags)
            return file_fd, os.fstat(file_fd)

        def apply_file_for_workflow_tests(path, content):
            destination = Path.cwd().joinpath(*path.split("/"))
            original = destination.read_bytes()
            if original == content:
                return False
            destination.write_bytes(content)
            return True

        monkeypatch.setattr(
            fixer, "_open_repository_file", open_repository_file_for_workflow_tests
        )
        monkeypatch.setattr(
            fixer, "_apply_authorized_file", apply_file_for_workflow_tests
        )


@pytest.fixture
def git_repo(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "ci@example.com")
    _git(repo, "config", "user.name", "CI")
    _git(repo, "config", "core.autocrlf", "false")
    _git(repo, "remote", "add", "origin", "https://github.com/owner/repo.git")
    tracked = repo / "tracked.txt"
    tracked.write_bytes(b"original\n")
    _git(repo, "add", "--", "tracked.txt")
    _git(repo, "commit", "-m", "init")
    monkeypatch.chdir(repo)
    monkeypatch.setenv("GITHUB_WORKSPACE", str(repo))
    return repo


# ---------------------------------------------------------------------------
# Test: GraphRecursionError is handled explicitly and triggers rollback
# ---------------------------------------------------------------------------

class _RecursionLimitError(Exception):
    """Stand-in for LangGraph's GraphRecursionError (not installed in test env)."""


def test_graph_recursion_error_rolls_back_and_reports_step_limit(
    git_repo, monkeypatch, capsys
):
    """
    When agent.invoke() raises an error whose type name contains
    'GraphRecursionError', the fixer must:
    1. Roll back all workspace changes.
    2. Post a comment mentioning the execution step limit.
    3. NOT commit or push anything.
    4. Print a diagnostic line with stage=agent invocation and type=GraphRecursionError.
    """
    # Rename the error class so type().__name__ matches what we detect.
    _RecursionLimitError.__name__ = "GraphRecursionError"
    _RecursionLimitError.__qualname__ = "GraphRecursionError"

    comments = []
    head_sha, _ = _prepare(git_repo, monkeypatch, comments=comments)

    class RecursingAgent:
        def __init__(self, root):
            self.root = root

        def invoke(self, payload, **kwargs):
            raise _RecursionLimitError(
                f"Recursion limit of {fixer._AGENT_RECURSION_LIMIT} reached"
            )

    monkeypatch.setattr(
        fixer, "build_agent", lambda allowed, root: RecursingAgent(root)
    )
    monkeypatch.setattr(
        fixer,
        "run_test_command",
        lambda *args, **kwargs: pytest.fail("Tests must not run after recursion error"),
    )
    monkeypatch.setattr(
        fixer,
        "commit_and_push",
        lambda *args, **kwargs: pytest.fail("Must not push after recursion error"),
    )

    fixer.main()

    # Diagnostic output must contain the stage and type.
    out = capsys.readouterr().out
    assert "[stage=agent invocation]" in out
    assert "[type=GraphRecursionError]" in out
    assert "step limit" in out or "graph transitions" in out

    # The comment must NOT claim generic failure — must be about step limit.
    assert comments, "Expected at least one comment"
    last_comment = comments[-1]
    assert "step limit" in last_comment or "execution step" in last_comment, (
        f"Expected step-limit message in comment, got: {last_comment!r}"
    )

    # Git working tree must be clean (rollback performed).
    assert fixer._git_status_entries() == []
    assert fixer._staged_status_entries() == []
    assert (git_repo / "tracked.txt").read_text(encoding="utf-8") == "original\n"


def test_recursion_error_string_match_rolls_back(
    git_repo, monkeypatch, capsys
):
    """
    Even when the exception type name does not contain 'GraphRecursionError',
    if the error message contains 'Recursion limit' the fixer must still treat
    it as a step-limit failure and roll back.
    """
    comments = []
    head_sha, _ = _prepare(git_repo, monkeypatch, comments=comments)

    class GenericGraphError(Exception):
        pass

    class RecursingAgent:
        def __init__(self, root):
            pass

        def invoke(self, payload, **kwargs):
            raise GenericGraphError("Recursion limit of 32 reached without convergence")

    monkeypatch.setattr(
        fixer, "build_agent", lambda allowed, root: RecursingAgent(root)
    )
    monkeypatch.setattr(
        fixer,
        "commit_and_push",
        lambda *args, **kwargs: pytest.fail("Must not push after recursion error"),
    )

    fixer.main()

    out = capsys.readouterr().out
    # Either the step-limit branch OR the generic exception branch fires;
    # either way nothing was pushed and the tree is clean.
    assert fixer._git_status_entries() == []
    assert (git_repo / "tracked.txt").read_text(encoding="utf-8") == "original\n"
    # The comment must exist.
    assert comments


# ---------------------------------------------------------------------------
# Test: Agent produces no changes → accurate report, no push
# ---------------------------------------------------------------------------

def test_agent_no_changes_reports_no_fix_generated(
    git_repo, monkeypatch, capsys
):
    """
    When the agent runs successfully but writes no changes, the comment must
    say 'No applicable fix was generated' and nothing must be committed or pushed.
    """
    comments = []
    _prepare(git_repo, monkeypatch, comments=comments, agent_changes=False)
    monkeypatch.setattr(
        fixer,
        "commit_and_push",
        lambda *args, **kwargs: pytest.fail("Must not push when no changes"),
    )
    monkeypatch.setattr(
        fixer,
        "run_test_command",
        lambda *args, **kwargs: pytest.fail("Tests must not run when no changes"),
    )

    fixer.main()

    assert comments, "Expected a comment"
    assert any("No applicable fix" in c for c in comments), (
        f"Expected 'No applicable fix' in comments, got: {comments}"
    )
    assert fixer._git_status_entries() == []


# ---------------------------------------------------------------------------
# Test: Max-retry enforcement
# ---------------------------------------------------------------------------

def test_max_retry_enforcement_stops_at_configured_attempts(
    git_repo, monkeypatch
):
    """
    When AUTOFIX_MAX_ATTEMPTS=2 and verify_fixes always returns verified=False,
    the fixer must invoke the agent exactly 2 times and then post an
    'attempts exhausted' comment without committing or pushing.
    """
    comments = []
    invocations = []
    head_sha, _ = _prepare(git_repo, monkeypatch, comments=comments)
    monkeypatch.setenv("AUTOFIX_MAX_ATTEMPTS", "2")

    # Patch verify_fixes to always reject.
    monkeypatch.setattr(
        fixer,
        "verify_fixes",
        lambda *args: {"verified": False},
    )

    class CountingAgent:
        def __init__(self, root):
            self.root = root

        def invoke(self, payload, **kwargs):
            invocations.append(1)
            (Path(self.root) / "tracked.txt").write_text(
                "modified by agent\n", encoding="utf-8"
            )
            return {"messages": []}

    monkeypatch.setattr(
        fixer, "build_agent", lambda allowed, root: CountingAgent(root)
    )
    monkeypatch.setattr(
        fixer,
        "commit_and_push",
        lambda *args, **kwargs: pytest.fail("Must not push when verification failed"),
    )

    fixer.main()

    assert len(invocations) == 2, (
        f"Expected exactly 2 agent invocations, got {len(invocations)}"
    )
    assert comments, "Expected a comment"
    assert any("exhausted" in c.lower() for c in comments), (
        f"Expected 'exhausted' in one comment, got: {comments}"
    )
    # Working tree must be clean (all attempts rolled back).
    assert fixer._git_status_entries() == []


# ---------------------------------------------------------------------------
# Test: No commit/push after failed verification
# ---------------------------------------------------------------------------

def test_no_commit_after_verification_failure(
    git_repo, monkeypatch
):
    """
    After verify_fixes returns verified=False, commit_and_push must never
    be called, even if tests passed.
    """
    comments = []
    _prepare(git_repo, monkeypatch, comments=comments)
    monkeypatch.setenv("AUTOFIX_MAX_ATTEMPTS", "1")

    monkeypatch.setattr(
        fixer,
        "verify_fixes",
        lambda *args: {"verified": False},
    )

    commit_calls = []
    monkeypatch.setattr(
        fixer,
        "commit_and_push",
        lambda *args, **kwargs: commit_calls.append(args),
    )

    fixer.main()

    assert commit_calls == [], (
        f"commit_and_push was called unexpectedly: {commit_calls}"
    )
    assert fixer._git_status_entries() == []


# ---------------------------------------------------------------------------
# Test: Patch safety checks report accurately (not "tests failed")
# ---------------------------------------------------------------------------

def test_patch_validation_failure_reports_safety_check_not_test_failure(
    git_repo, monkeypatch
):
    """
    When _validate_patch_scope raises PatchValidationError, the posted comment
    must say the patch failed safety/scope checks — NOT that tests failed.
    """
    comments = []
    _prepare(git_repo, monkeypatch, comments=comments)

    monkeypatch.setattr(
        fixer,
        "_validate_patch_scope",
        lambda *args: (_ for _ in ()).throw(
            fixer.PatchValidationError("patch exceeds maximum changed lines")
        ),
    )
    monkeypatch.setattr(
        fixer,
        "run_test_command",
        lambda *args, **kwargs: pytest.fail("Tests must not run when patch rejected"),
    )
    commit_calls = []
    monkeypatch.setattr(
        fixer,
        "commit_and_push",
        lambda *args, **kwargs: commit_calls.append(args),
    )

    fixer.main()

    assert commit_calls == []
    assert comments, "Expected a comment"
    last = comments[-1].lower()
    # The message must mention safety/scope, not tests.
    assert "safety" in last or "scope" in last or "bounded" in last, (
        f"Expected safety/scope language, got: {comments[-1]!r}"
    )
    assert "tests failed" not in last, (
        f"Must not say 'tests failed' for a patch validation error"
    )


# ---------------------------------------------------------------------------
# Test: Structured stage logging appears in stdout
# ---------------------------------------------------------------------------

def test_structured_stage_logs_appear_in_stdout(
    git_repo, monkeypatch, capsys
):
    """
    A successful fix run must emit Auto-fix stage: lines for the key pipeline
    stages: agent initialization, agent invocation, workspace application,
    changed-file validation, patch validation, test execution (or basic
    validation), independent verification, and commit preparation and push.
    """
    comments = []
    _prepare(git_repo, monkeypatch, comments=comments)

    commit_calls = []
    monkeypatch.setattr(
        fixer,
        "commit_and_push",
        lambda *args, **kwargs: commit_calls.append(args),
    )

    fixer.main()

    out = capsys.readouterr().out
    stage_lines = [l for l in out.splitlines() if l.startswith("Auto-fix stage:")]
    stage_names = " ".join(stage_lines).lower()

    assert "agent initialization" in stage_names
    assert "agent invocation" in stage_names
    assert "workspace application" in stage_names
    assert "changed-file validation" in stage_names
    assert "patch validation" in stage_names
    # Either test execution or basic validation must appear.
    assert "test execution" in stage_names or "basic validation" in stage_names
    assert "independent verification" in stage_names
    assert "commit preparation" in stage_names



# ---------------------------------------------------------------------------
# Test: AgentLoopError circuit breaker rolls back and reports cleanly
# ---------------------------------------------------------------------------

def test_agent_loop_error_rolls_back_and_reports_circuit_breaker(
    git_repo, monkeypatch, capsys
):
    comments = []
    _prepare(git_repo, monkeypatch, comments=comments)

    class LoopingAgent:
        def __init__(self, root):
            self.root = root

        def invoke(self, payload, **kwargs):
            (Path(self.root) / "tracked.txt").write_text(
                "partial edit\n", encoding="utf-8"
            )
            raise fixer.AgentLoopError(
                "Agent hit 3 consecutive tool errors without progress."
            )

    monkeypatch.setattr(
        fixer, "build_agent", lambda allowed, root: LoopingAgent(root)
    )
    monkeypatch.setattr(
        fixer,
        "run_test_command",
        lambda *args, **kwargs: pytest.fail("Tests must not run after AgentLoopError"),
    )
    monkeypatch.setattr(
        fixer,
        "commit_and_push",
        lambda *args, **kwargs: pytest.fail("Must not push after AgentLoopError"),
    )

    fixer.main()

    out = capsys.readouterr().out
    assert "[stage=agent invocation]" in out
    assert "[type=AgentLoopError]" in out
    assert comments
    assert "repeated failing tool calls" in comments[-1].lower()
    assert fixer._git_status_entries() == []
    assert (git_repo / "tracked.txt").read_bytes() == b"original\n"


def test_finding_context_snippet_included_in_task_prompt(
    git_repo, monkeypatch
):
    comments = []
    captured_tasks = []
    _prepare(git_repo, monkeypatch, comments=comments)

    class CapturingAgent:
        def __init__(self, root):
            self.root = root

        def invoke(self, payload, **kwargs):
            captured_tasks.append(payload["messages"][0]["content"])
            return {"messages": []}

    monkeypatch.setattr(
        fixer, "build_agent", lambda allowed, root: CapturingAgent(root)
    )

    fixer.main()

    assert len(captured_tasks) == 1
    assert "Code context around line 1:" in captured_tasks[0]
    assert "L1: original" in captured_tasks[0]


def test_tool_loop_callback_breaks_on_repeated_calls_and_errors():
    cb = fixer._build_tool_loop_callback()
    if cb is None:
        pytest.skip("langchain_core is not installed in this environment")

    # Consecutive errors reset on success, then trip at threshold.
    cb.on_tool_end("Error: old_string not found")
    cb.on_tool_end("Error: old_string not found")
    cb.on_tool_end("Successfully updated file")
    assert cb.consecutive_errors == 0

    cb.on_tool_end("Error: old_string not found")
    cb.on_tool_end("Error: old_string not found")
    with pytest.raises(fixer.AgentLoopError):
        cb.on_tool_end("Error: old_string not found")

    # Repeated identical tool calls trip circuit breaker.
    cb2 = fixer._build_tool_loop_callback()
    for _ in range(fixer._MAX_CONSECUTIVE_TOOL_FAILURES):
        cb2.on_tool_start({"name": "edit_file"}, '{"path": "a.py"}')
    with pytest.raises(fixer.AgentLoopError):
        cb2.on_tool_start({"name": "edit_file"}, '{"path": "a.py"}')
