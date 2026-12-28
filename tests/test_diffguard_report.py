import hashlib
import hmac
import json

import pytest

import diffguard_report
import review

TEST_CREDENTIAL_ID = "dgac_" + "a" * 32
TEST_CREDENTIAL_SECRET = "s" * 43
TEST_CREDENTIAL = f"{TEST_CREDENTIAL_ID}.{TEST_CREDENTIAL_SECRET}"


def _set_report_env(monkeypatch, tmp_path, *, outcome="success"):
    report_file = tmp_path / "report.json"
    monkeypatch.setenv("DIFFGUARD_URL", "https://app.example.test")
    monkeypatch.setenv("DIFFGUARD_TOKEN", TEST_CREDENTIAL)
    monkeypatch.setenv("DIFFGUARD_REPORT_FILE", str(report_file))
    monkeypatch.setenv("GITHUB_REPOSITORY", "acme-org/api")
    monkeypatch.setenv("PR_NUMBER", "42")
    monkeypatch.setenv("PR_HEAD_SHA", "a" * 40)
    monkeypatch.setenv("PR_TITLE", "Add checkout flow")
    monkeypatch.setenv("DIFFGUARD_REPOSITORY_ID", "1001")
    monkeypatch.setenv("GITHUB_RUN_ID", "9001")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "1")
    monkeypatch.setenv("GITHUB_WORKFLOW", "AI Review")
    monkeypatch.setenv("REVIEW_OUTCOME", outcome)
    return report_file


def test_reporting_is_disabled_without_config(monkeypatch, capsys):
    for name in ("DIFFGUARD_URL", "DIFFGUARD_TOKEN", "DIFFGUARD_REPORT_FILE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GITHUB_REPOSITORY", "acme-org/api")
    monkeypatch.setenv("PR_NUMBER", "42")
    monkeypatch.setenv("PR_HEAD_SHA", "a" * 40)
    monkeypatch.setenv("GITHUB_RUN_ID", "9001")

    # Calls do nothing when the optional inputs are absent.
    diffguard_report.write_result_state(
        status="completed", head_sha="a" * 40, summary="Ok", findings=[]
    )
    assert diffguard_report.run("result") == 0
    assert diffguard_report.run("running") == 0
    assert capsys.readouterr().out == ""


def test_write_result_state_maps_findings_and_pr_metadata(monkeypatch, tmp_path):
    report_file = _set_report_env(monkeypatch, tmp_path)
    pr_info = {
        "title": "Add checkout flow",
        "state": "open",
        "html_url": "https://github.com/acme-org/api/pull/42",
    }
    issues = [
        {
            "path": "src/checkout.ts",
            "line": 18,
            "category": "correctness",
            "severity": "high",
            "confidence": 0.92,
            "body": "Body text",
            "explanation": "Cart can be empty.",
            "impact": "Crash",
            "remediation": "Check length.",
        },
        {
            "path": "src/old.ts",
            "diff_side": "LEFT",
            "diff_line": 9,
            "category": "security",
            "severity": "critical",
            "confidence": 0.99,
            "explanation": "Removed guard.",
            "impact": "",
            "remediation": "",
        },
    ]

    diffguard_report.write_result_state(
        status="completed",
        head_sha="a" * 40,
        pr_info=pr_info,
        summary="One high finding.",
        findings=issues,
    )

    state = json.loads(report_file.read_text(encoding="utf-8"))
    assert state["status"] == "completed"
    assert state["headSha"] == "a" * 40
    assert state["pullRequest"]["title"] == "Add checkout flow"
    assert state["pullRequest"]["state"] == "open"
    assert state["summary"] == "One high finding."
    assert state["findings"][0] == {
        "path": "src/checkout.ts",
        "line": 18,
        "category": "correctness",
        "severity": "high",
        "confidence": 0.92,
        "explanation": "Cart can be empty.",
        "impact": "Crash",
        "remediation": "Check length.",
    }
    # LEFT findings use diff_line as the reported line and keep the explanation.
    assert state["findings"][1]["line"] == 9
    assert state["findings"][1]["explanation"] == "Removed guard."


def test_build_payload_shapes_completed_and_running_results(monkeypatch, tmp_path):
    report_file = _set_report_env(monkeypatch, tmp_path)
    state = {
        "status": "completed",
        "headSha": "a" * 40,
        "pullRequest": {"title": "Add checkout flow", "state": "open"},
        "summary": "One finding.",
        "findings": [
            {
                "path": "src/a.ts",
                "line": 1,
                "category": "correctness",
                "severity": "high",
                "confidence": 0.9,
                "explanation": "Bad code.",
                "impact": "",
                "remediation": "",
            }
        ],
        "error": None,
    }
    report_file.write_text(json.dumps(state), encoding="utf-8")

    payload = diffguard_report.build_payload(state, event="result")
    assert payload["version"] == 1
    assert payload["status"] == "completed"
    assert payload["repository"] == {"fullName": "acme-org/api", "id": 1001}
    assert payload["pullRequest"] == {
        "number": 42,
        "title": "Add checkout flow",
        "headSha": "a" * 40,
        "state": "open",
    }
    assert payload["workflowRun"] == {
        "id": 9001,
        "attempt": 1,
        "name": "AI Review",
        "status": "completed",
        "conclusion": "success",
    }
    assert payload["summary"] == "One finding."
    assert payload["findings"][0]["explanation"] == "Bad code."
    assert "error" not in payload

    running = diffguard_report.build_payload(None, event="running")
    assert running["status"] == "running"
    assert running["workflowRun"]["status"] == "in_progress"
    assert running["workflowRun"]["conclusion"] is None
    assert running["findings"] == []
    assert running["summary"] is None


def test_failed_payload_reports_error_and_correct_conclusion(monkeypatch, tmp_path):
    _set_report_env(monkeypatch, tmp_path)
    timeout = diffguard_report.build_payload(
        {
            "status": "failed",
            "headSha": "a" * 40,
            "error": {"code": "timeout", "message": "NVIDIA API timed out."},
            "findings": [],
        }
    )
    assert timeout["status"] == "failed"
    assert timeout["workflowRun"]["status"] == "completed"
    assert timeout["workflowRun"]["conclusion"] == "timed_out"
    assert timeout["error"] == {"code": "timeout", "message": "NVIDIA API timed out."}
    assert timeout["findings"] == []
    assert timeout["summary"] is None

    cancelled = diffguard_report.build_payload(
        {
            "status": "failed",
            "headSha": "a" * 40,
            "error": {"code": "cancelled", "message": "Workflow run was cancelled."},
        }
    )
    assert cancelled["workflowRun"]["conclusion"] == "cancelled"

    generic = diffguard_report.build_payload({"status": "completed"})
    assert generic["summary"] == "Review completed."


def test_send_report_signs_raw_body_and_never_prints_token(
    monkeypatch, tmp_path, capsys
):
    _set_report_env(monkeypatch, tmp_path)
    payload = diffguard_report.build_payload(
        {"status": "completed", "headSha": "a" * 40, "summary": "Ok", "findings": []}
    )
    calls = []

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"ok": True, "reviewId": "review-1"}

    def fake_post(url, data, headers, timeout):
        calls.append({"url": url, "data": data, "headers": headers, "timeout": timeout})
        return FakeResponse()

    monkeypatch.setattr(diffguard_report.requests, "post", fake_post)
    result = diffguard_report.send_report(payload, event="result")

    assert result == {"ok": True, "reviewId": "review-1"}
    assert len(calls) == 1
    call = calls[0]
    assert call["url"] == "https://app.example.test/api/v1/action/results"
    raw = call["data"].decode("utf-8")
    assert TEST_CREDENTIAL not in raw
    assert TEST_CREDENTIAL_SECRET not in raw
    assert TEST_CREDENTIAL_SECRET not in json.dumps(call["headers"])
    assert TEST_CREDENTIAL_SECRET not in capsys.readouterr().out
    assert call["headers"]["X-DiffGuard-Key-Id"] == TEST_CREDENTIAL_ID
    assert call["headers"]["X-DiffGuard-Delivery"] == "gha:9001:1:completed:aaaaaaaaaaaaaaaa"
    expected = hmac.new(
        TEST_CREDENTIAL_SECRET.encode("utf-8"),
        (
            call["headers"]["X-DiffGuard-Timestamp"]
            + "\n"
            + call["headers"]["X-DiffGuard-Delivery"]
            + "\n"
            + raw
        ).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    assert call["headers"]["X-DiffGuard-Signature"] == f"sha256={expected}"


def test_send_report_rejects_malformed_or_shared_credentials(monkeypatch, tmp_path):
    _set_report_env(monkeypatch, tmp_path)
    payload = diffguard_report.build_payload(
        {"status": "completed", "headSha": "a" * 40, "summary": "Ok"}
    )
    for bad in (
        "action-secret-token",
        f"{TEST_CREDENTIAL_ID}.short",
        f"not-a-key.{TEST_CREDENTIAL_SECRET}",
        f"{TEST_CREDENTIAL_ID}.{TEST_CREDENTIAL_SECRET}.extra",
    ):
        monkeypatch.setenv("DIFFGUARD_TOKEN", bad)
        with pytest.raises(diffguard_report.DiffGuardReportError) as exc:
            diffguard_report.send_report(payload)
        assert "dgac_<id>.<secret>" in str(exc.value)
        assert bad not in str(exc.value)


def test_send_report_surfaces_server_and_transport_errors(monkeypatch, tmp_path):
    _set_report_env(monkeypatch, tmp_path)
    payload = diffguard_report.build_payload(
        {"status": "completed", "headSha": "a" * 40, "summary": "Ok"}
    )

    class RejectedResponse:
        status_code = 401

        def json(self):
            return {"error": "Invalid signature."}

    monkeypatch.setattr(
        diffguard_report.requests,
        "post",
        lambda *args, **kwargs: RejectedResponse(),
    )
    with pytest.raises(diffguard_report.DiffGuardReportError) as exc:
        diffguard_report.send_report(payload)
    assert "HTTP 401" in str(exc.value)
    assert "Invalid signature." in str(exc.value)

    def fail_post(*args, **kwargs):
        raise diffguard_report.requests.ConnectionError("network down")

    monkeypatch.setattr(diffguard_report.requests, "post", fail_post)
    with pytest.raises(diffguard_report.DiffGuardReportError) as exc:
        diffguard_report.send_report(payload)
    assert "transport error" in str(exc.value)


def test_report_run_uses_missing_state_as_failed_and_reports_cancelled(
    monkeypatch, tmp_path, capsys
):
    report_file = _set_report_env(monkeypatch, tmp_path, outcome="cancelled")
    assert not report_file.exists()
    sent = []

    def fake_send(payload, event="result"):
        sent.append((payload, event))
        return {"ok": True}

    monkeypatch.setattr(diffguard_report, "send_report", fake_send)
    assert diffguard_report.run("result") == 0
    assert len(sent) == 1
    payload, event = sent[0]
    assert event == "result"
    assert payload["status"] == "failed"
    assert payload["workflowRun"]["conclusion"] == "cancelled"
    assert payload["error"] == {
        "code": "cancelled",
        "message": "Workflow run was cancelled.",
    }
    assert TEST_CREDENTIAL_SECRET not in capsys.readouterr().out


def test_review_records_validated_results_and_failures_for_diffguard(
    monkeypatch, tmp_path
):
    report_file = _set_report_env(monkeypatch, tmp_path)
    posted = []
    model_result = {
        "summary": "One correctness issue.",
        "issues": [
            {
                "path": "src/example.py",
                "line": 2,
                "category": "correctness",
                "severity": "high",
                "confidence": 0.95,
                "body": "Handle this changed value.",
                "explanation": "The changed value can be incorrect.",
                "impact": "",
                "remediation": "Validate the value.",
            }
        ],
    }
    monkeypatch.setattr(
        review,
        "get_pr_info",
        lambda *args: {
            "head": {"sha": "a" * 40},
            "title": "Add checkout flow",
            "state": "open",
            "html_url": "https://github.com/acme-org/api/pull/42",
        },
    )
    monkeypatch.setattr(
        review,
        "get_changed_files",
        lambda *args: [
            {
                "path": "src/example.py",
                "patch": "@@ -1 +1,2 @@\n context\n+new code\n",
            }
        ],
    )
    monkeypatch.setattr(
        review.llm_review,
        "review_diff",
        lambda files: review.llm_review.validate_review(model_result, files),
    )
    monkeypatch.setattr(
        review, "post_review", lambda *args: posted.append(args)
    )
    monkeypatch.setenv("GITHUB_REPOSITORY", "acme-org/api")
    monkeypatch.setenv("PR_NUMBER", "42")
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")

    review.main()

    assert len(posted) == 1
    state = json.loads(report_file.read_text(encoding="utf-8"))
    assert state["status"] == "completed"
    assert state["headSha"] == "a" * 40
    assert state["summary"] == "One correctness issue."
    assert len(state["findings"]) == 1
    assert state["findings"][0]["path"] == "src/example.py"
    assert state["findings"][0]["explanation"] == "The changed value can be incorrect."


def test_review_records_failure_state_when_previous_report_is_replaced(
    monkeypatch, tmp_path
):
    report_file = _set_report_env(monkeypatch, tmp_path)
    monkeypatch.setenv("GITHUB_REPOSITORY", "acme-org/api")
    monkeypatch.setenv("PR_NUMBER", "42")
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.setattr(
        review, "get_pr_info", lambda *args: {"head": {"sha": "a" * 40}}
    )

    def fail_files(*args):
        raise review.GitHubAPIError("GitHub API request timed out after retries.")

    monkeypatch.setattr(review, "get_changed_files", fail_files)
    with pytest.raises(SystemExit) as exc:
        review.run()
    assert exc.value.code == 1
    state = json.loads(report_file.read_text(encoding="utf-8"))
    assert state["status"] == "failed"
    assert state["error"] == {
        "code": "timeout",
        "message": "GitHub API request timed out after retries.",
    }

    payload = diffguard_report.build_payload(state, event="result")
    assert payload["workflowRun"]["conclusion"] == "timed_out"
    assert payload["status"] == "failed"


def test_autofix_sanitization_redacts_secrets_and_truncates():
    raw = (
        "failed Authorization: Bearer ghp_secret123456\n"
        "url https://user:password@example.test/repo\n"
        "API_KEY=supersecretvalue nvapi-abc123 "
        + "x" * 300
    )
    clean = diffguard_report.sanitize_text(raw, ["supersecretvalue"], 120)
    assert "ghp_secret123456" not in clean
    assert "user:password" not in clean
    assert "https://user:password" not in clean
    assert "supersecretvalue" not in clean
    assert "nvapi-abc123" not in clean
    assert "[redacted]" in clean
    assert "[redacted-url]" in clean
    assert clean.endswith("...[truncated]")
    assert len(clean) <= 120 + len("\n...[truncated]")

    command = diffguard_report.safe_command(
        ["pytest", "-k", "ghp_secret123456"], ["ghp_secret123456", "other"]
    )
    assert command is not None
    assert "ghp_secret123456" not in command
    assert "[redacted]" in command


def test_autofix_payload_uses_signed_autofix_endpoint_and_content_delivery(monkeypatch, tmp_path):
    report_file = _set_report_env(monkeypatch, tmp_path)
    autofix_file = tmp_path / "autofix.json"
    monkeypatch.setenv("DIFFGUARD_AUTOFIX_FILE", str(autofix_file))
    state = {
        "enabled": True,
        "status": "succeeded",
        "maxAttempts": 2,
        "eligibleCount": 1,
        "excludedCount": 0,
        "exclusionReasons": {},
        "eligibleFindings": [
            {
                "key": "finding-" + "1" * 16,
                "path": "src/example.py",
                "line": 2,
                "category": "correctness",
                "severity": "high",
                "confidence": 0.95,
            }
        ],
        "excludedFindings": [],
        "attempts": [
            {
                "attemptNumber": 1,
                "status": "succeeded",
                "findingKeys": ["finding-" + "1" * 16],
                "changedFiles": ["src/example.py"],
                "commitSha": "b" * 40,
                "commitUrl": "https://github.com/acme-org/api/commit/" + "b" * 40,
                "startedAt": "2026-12-23T10:01:00.000Z",
                "completedAt": "2026-12-23T10:02:00.000Z",
                "failureReason": None,
                "rollbackStatus": None,
                "test": {
                    "kind": "test",
                    "command": "pytest -q",
                    "status": "passed",
                    "exitCode": 0,
                    "timedOut": False,
                    "output": "1 passed",
                    "failureReason": None,
                },
                "verification": {
                    "status": "passed",
                    "failureReason": None,
                    "completedAt": "2026-12-23T10:02:00.000Z",
                },
            }
        ],
        "startedAt": "2026-12-23T10:00:00.000Z",
        "completedAt": "2026-12-23T10:02:00.000Z",
        "failureReason": None,
    }
    assert diffguard_report.write_autofix_state(state) == str(autofix_file)
    assert diffguard_report.read_autofix_state() == state

    payload = diffguard_report.build_autofix_payload(state)
    assert payload["version"] == 1
    assert payload["repository"] == {"fullName": "acme-org/api", "id": 1001}
    assert payload["pullRequest"] == {"number": 42, "headSha": "a" * 40}
    assert payload["workflowRun"] == {"id": 9001, "attempt": 1}
    assert payload["autofix"] == state

    calls = []

    class FakeResponse:
        status_code = 200

        def json(self):
            return {"ok": True, "reviewId": "review-1"}

    def fake_post(url, data, headers, timeout):
        calls.append({"url": url, "data": data, "headers": headers, "timeout": timeout})
        return FakeResponse()

    monkeypatch.setattr(diffguard_report.requests, "post", fake_post)
    sent = diffguard_report.send_report(payload, event="autofix")
    assert sent == {"ok": True, "reviewId": "review-1"}
    call = calls[0]
    assert call["url"] == "https://app.example.test/api/v1/action/autofix"
    raw = call["data"].decode("utf-8")
    assert TEST_CREDENTIAL not in raw
    assert TEST_CREDENTIAL_SECRET not in raw
    assert TEST_CREDENTIAL_SECRET not in json.dumps(call["headers"])
    assert call["headers"]["X-DiffGuard-Key-Id"] == TEST_CREDENTIAL_ID
    delivery = call["headers"]["X-DiffGuard-Delivery"]
    assert delivery.startswith("gha:9001:1:autofix:aaaaaaaaaaaaaaaa:")
    assert len(delivery.rsplit(":", 1)[-1]) == 12
    expected = hmac.new(
        TEST_CREDENTIAL_SECRET.encode("utf-8"),
        (
            call["headers"]["X-DiffGuard-Timestamp"]
            + "\n"
            + delivery
            + "\n"
            + raw
        ).encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    assert call["headers"]["X-DiffGuard-Signature"] == f"sha256={expected}"

    changed = dict(state, status="unverified", completedAt="2026-12-23T10:03:00.000Z")
    assert diffguard_report._autofix_delivery_id(
        diffguard_report.build_autofix_payload(changed)
    ) != delivery


def test_autofix_report_run_reads_state_and_remains_optional(monkeypatch, tmp_path, capsys):
    _set_report_env(monkeypatch, tmp_path)
    autofix_file = tmp_path / "autofix.json"
    monkeypatch.setenv("DIFFGUARD_AUTOFIX_FILE", str(autofix_file))
    state = {
        "enabled": True,
        "status": "failed",
        "maxAttempts": 1,
        "eligibleCount": 0,
        "excludedCount": 0,
        "exclusionReasons": {},
        "eligibleFindings": [],
        "excludedFindings": [],
        "attempts": [],
        "startedAt": "2026-12-23T10:00:00.000Z",
        "completedAt": "2026-12-23T10:01:00.000Z",
        "failureReason": "agent_initialization_failed",
    }
    sent = []

    def fake_send(payload, event="result"):
        sent.append((payload, event))
        return {"ok": True}

    monkeypatch.setattr(diffguard_report, "send_report", fake_send)

    with pytest.raises(diffguard_report.DiffGuardReportError) as exc:
        diffguard_report.run("autofix")
    assert "missing" in str(exc.value)

    diffguard_report.write_autofix_state(state)
    assert diffguard_report.run("autofix") == 0
    assert sent[-1][1] == "autofix"
    assert sent[-1][0]["autofix"] == state

    # The review state file can supply the snapshot when the autofix file is absent.
    autofix_file.unlink()
    report_file = tmp_path / "report.json"
    report_file.write_text(json.dumps({"status": "completed", "autofix": state}), encoding="utf-8")
    count = len(sent)
    assert diffguard_report.run("autofix") == 0
    assert len(sent) == count + 1
    assert sent[-1][0]["autofix"] == state

    # Standalone Action users with no DiffGuard configuration get no network traffic.
    sent.clear()
    monkeypatch.delenv("DIFFGUARD_URL")
    monkeypatch.delenv("DIFFGUARD_TOKEN")
    assert diffguard_report.reporting_enabled() is False
    assert diffguard_report.publish_autofix_state(state) is None
    assert diffguard_report.run("autofix") == 0
    assert sent == []
    assert TEST_CREDENTIAL_SECRET not in capsys.readouterr().out


def test_review_autofix_metadata_reports_eligibility_without_finding_text(monkeypatch):
    import review

    eligible = {
        "path": "src/example.py",
        "line": 2,
        "category": "correctness",
        "severity": "high",
        "confidence": 0.95,
        "body": "Handle this changed value.",
        "explanation": "The changed value can be incorrect.",
        "impact": "",
        "remediation": "Validate the value.",
    }
    excluded = dict(eligible, confidence=0.4, line=9)
    monkeypatch.delenv("ENABLE_AUTOFIX", raising=False)
    disabled = review._autofix_metadata([eligible, excluded])
    assert disabled["enabled"] is False
    assert disabled["status"] == "disabled"
    assert disabled["eligibleCount"] == 1
    assert disabled["excludedCount"] == 1
    assert disabled["exclusionReasons"] == {"below_confidence": 1}
    key = disabled["eligibleFindings"][0]["key"]
    assert key.startswith("finding-")
    assert len(key) == len("finding-") + 16
    assert all(char in "0123456789abcdef" for char in key[len("finding-") :])
    assert "Handle this changed value." not in json.dumps(disabled)

    monkeypatch.setenv("ENABLE_AUTOFIX", "true")
    enabled = review._autofix_metadata([eligible, excluded])
    assert enabled["enabled"] is True
    assert enabled["status"] == "running"
    assert enabled["eligibleCount"] == 1
    assert enabled["excludedFindings"][0]["reason"] == "below_confidence"
    assert enabled["excludedFindings"][0]["path"] == "src/example.py"
    assert enabled["excludedFindings"][0]["line"] == 9

    none = review._autofix_metadata([excluded])
    assert none["status"] == "not_eligible"
    assert none["eligibleCount"] == 0


def test_fixer_lifecycle_reports_attempts_rollbacks_and_commit_evidence(monkeypatch, tmp_path):
    _set_report_env(monkeypatch, tmp_path)
    import fixer

    snapshots = []
    monkeypatch.setattr(
        diffguard_report,
        "publish_autofix_state",
        lambda state, secrets=None: snapshots.append(json.loads(json.dumps(state))),
    )
    fixer._AUTOFIX_REPORT = None
    fixer._AUTOFIX_SECRETS = ["ghp_secret123456"]
    fixer._AUTOFIX_FINDING_KEYS = []
    finding = {
        "id": "finding-" + "1" * 16,
        "path": "src/a.py",
        "line": 3,
        "category": "correctness",
        "severity": "high",
        "confidence": 0.9,
    }

    fixer._autofix_report_start([finding], 2)
    fixer._attempt_begin(1)
    fixer._attempt_set_changed_files(["src/a.py"])
    fixer._attempt_set_test(
        {
            "passed": False,
            "exit_code": 1,
            "timed_out": False,
            "output": "failed ghp_secret123456",
        },
        True,
        "pytest -q",
    )
    fixer._attempt_set_failure("test_validation_failed")
    fixer._attempt_rollback(True, "test_validation_failed")
    fixer._attempt_begin(2)
    fixer._attempt_set_changed_files(["src/a.py"])
    fixer._attempt_set_test(
        {"passed": True, "exit_code": 0, "timed_out": False, "output": "1 passed"},
        True,
        "pytest -q",
    )
    fixer._attempt_set_verification("passed")
    assert fixer._attempt_commit("acme-org/api", "b" * 40) is True
    fixer._autofix_report_finish("succeeded")

    final = snapshots[-1]
    assert final["status"] == "succeeded"
    assert final["enabled"] is True
    assert final["eligibleCount"] == 1
    assert final["maxAttempts"] == 2
    assert final["startedAt"].endswith("Z")
    assert final["completedAt"].endswith("Z")
    assert len(final["attempts"]) == 2
    first, second = final["attempts"]
    assert first["attemptNumber"] == 1
    assert first["status"] == "rolled_back"
    assert first["rollbackStatus"] == "verified"
    assert first["failureReason"] == "test_validation_failed"
    assert first["test"]["status"] == "failed"
    assert first["test"]["exitCode"] == 1
    assert "ghp_secret123456" not in json.dumps(first)
    assert second["attemptNumber"] == 2
    assert second["status"] == "succeeded"
    assert second["commitSha"] == "b" * 40
    assert second["commitUrl"] == "https://github.com/acme-org/api/commit/" + "b" * 40
    assert second["test"]["status"] == "passed"
    assert second["verification"]["status"] == "passed"
    assert second["findingKeys"] == [finding["id"]]

    # A basic validation push without independent verification is unverified.
    snapshots.clear()
    fixer._autofix_report_start([finding], 1)
    fixer._attempt_begin(1)
    fixer._attempt_set_changed_files(["src/a.py"])
    fixer._attempt_set_test(
        {"passed": True, "exit_code": 0, "timed_out": False, "output": "ok"},
        False,
        None,
    )
    assert fixer._attempt_commit("acme-org/api", "c" * 40) is True
    fixer._autofix_report_finish("unverified")
    unverified = snapshots[-1]
    assert unverified["status"] == "unverified"
    assert unverified["attempts"][0]["status"] == "unverified"
    assert unverified["attempts"][0]["test"]["kind"] == "basic_validation"
    assert unverified["attempts"][0]["verification"]["status"] == "not_performed"

    # A failed verification can never produce a committed or successful attempt.
    snapshots.clear()
    fixer._autofix_report_start([finding], 1)
    fixer._attempt_begin(1)
    fixer._attempt_set_changed_files(["src/a.py"])
    fixer._attempt_set_verification("failed", "verification_rejected")
    assert fixer._attempt_commit("acme-org/api", "d" * 40) is False
    blocked = snapshots[-1]
    assert blocked["attempts"][0]["status"] == "failed"
    assert blocked["attempts"][0]["commitSha"] is None
    assert blocked["attempts"][0]["verification"]["status"] == "failed"
    fixer._AUTOFIX_REPORT = None

    # With reporting disabled, the helpers are no-ops and create no snapshots.
    snapshots.clear()
    monkeypatch.delenv("DIFFGUARD_URL")
    monkeypatch.delenv("DIFFGUARD_TOKEN")
    fixer._autofix_report_start([finding], 1)
    assert fixer._AUTOFIX_REPORT is None
    fixer._attempt_begin(1)
    fixer._attempt_set_test(
        {"passed": True, "exit_code": 0, "timed_out": False, "output": "ok"},
        True,
        "pytest -q",
    )
    assert fixer._attempt_commit("acme-org/api", "e" * 40) is False
    fixer._autofix_report_finish("succeeded")
    assert snapshots == []
