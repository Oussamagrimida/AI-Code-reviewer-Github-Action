"""Optional DiffGuard SaaS reporting for review results.

Reporting is off unless DIFFGUARD_URL and DIFFGUARD_TOKEN are configured.
The standalone Action behavior does not change when these values are absent.
DIFFGUARD_TOKEN must be a repository-scoped credential in the form
"dgac_<key-id>.<secret>". The payload is signed with HMAC-SHA256 using the
secret. The key id is sent in a header; the secret is never sent in a request.
"""

import hashlib
import hmac
import json
import os
import re
import sys
import time
from urllib.parse import urlparse

import requests

_AUTH_HEADER_TEXT_RE = re.compile(
    r"(?i)(\bauthorization\s*['\"]?\s*[:=]\s*['\"]?)[^\r\n,]+"
)
_CREDENTIAL_ASSIGNMENT_TEXT_RE = re.compile(
    r"(?i)(\b(?:[A-Z0-9_]*(?:TOKEN|API[_-]?KEY|SECRET|PASSWORD)"
    r"|X-API-KEY)\b\s*[:=]\s*['\"]?)[^,\s'\"]+"
)
_SENSITIVE_URL_TEXT_RE = re.compile(
    r"(?i)\b(?:https?|ftp|ssh|git)://[^\s<>'\"]+|\bgit@github\.com:[^\s<>'\"]+"
)
_TOKEN_FORMAT_TEXT_RE = re.compile(
    r"(?i)\b(?:github_pat_[A-Za-z0-9_]+|gh[pousr]_[A-Za-z0-9_]+|"
    r"nvapi-[A-Za-z0-9_-]+|dgac_[0-9a-f]{32}\.[A-Za-z0-9_-]{43})\b"
)
_CONTROL_TEXT_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

MAX_FINDINGS = 500
_SHA_RE = re.compile(r"[0-9a-fA-F]{40}")
_CREDENTIAL_ID_RE = re.compile(r"dgac_[0-9a-f]{32}")
_CREDENTIAL_SECRET_RE = re.compile(r"[A-Za-z0-9_-]{43}")


class DiffGuardReportError(RuntimeError):
    """Raised when a result cannot be delivered to DiffGuard."""


def parse_credential(value):
    raw = value.strip()
    key_id, separator, secret = raw.partition(".")
    if (
        not separator
        or not _CREDENTIAL_ID_RE.fullmatch(key_id)
        or not _CREDENTIAL_SECRET_RE.fullmatch(secret)
    ):
        raise DiffGuardReportError(
            "DiffGuard credential must use the form dgac_<id>.<secret>."
        )
    return key_id, secret


def _report_file_path():
    value = os.environ.get("DIFFGUARD_REPORT_FILE", "").strip()
    return value or None


def _valid_sha(value):
    if isinstance(value, str) and _SHA_RE.fullmatch(value):
        return value.lower()
    return None


def _resolve_head_sha(explicit):
    for value in (
        explicit,
        os.environ.get("PR_HEAD_SHA"),
        os.environ.get("GITHUB_SHA"),
    ):
        sha = _valid_sha(value)
        if sha:
            return sha
    return None


def _pr_state(pr_info):
    if not isinstance(pr_info, dict):
        return "open"
    if pr_info.get("merged") or pr_info.get("merged_at"):
        return "merged"
    state = pr_info.get("state")
    return state if state in ("open", "closed") else "open"


def map_findings(issues):
    if not isinstance(issues, list):
        return []
    findings = []
    for issue in issues:
        if not isinstance(issue, dict):
            continue
        path = issue.get("path")
        if not isinstance(path, str) or not path.strip():
            continue
        raw_line = issue.get("line")
        if (
            isinstance(raw_line, bool)
            or not isinstance(raw_line, int)
            or raw_line < 1
        ):
            raw_line = issue.get("diff_line")
        line = (
            raw_line
            if isinstance(raw_line, int)
            and not isinstance(raw_line, bool)
            and raw_line > 0
            else None
        )
        explanation = issue.get("explanation")
        if not isinstance(explanation, str) or not explanation.strip():
            explanation = issue.get("body")
        if not isinstance(explanation, str) or not explanation.strip():
            continue
        remediation = issue.get("remediation")
        if not isinstance(remediation, str):
            remediation = issue.get("suggested_remediation")
        if not isinstance(remediation, str):
            remediation = ""
        impact = issue.get("impact")
        if not isinstance(impact, str):
            impact = ""
        findings.append(
            {
                "path": path,
                "line": line,
                "category": issue.get("category"),
                "severity": issue.get("severity"),
                "confidence": issue.get("confidence"),
                "explanation": explanation,
                "impact": impact,
                "remediation": remediation,
            }
        )
        if len(findings) >= MAX_FINDINGS:
            break
    return findings


def reporting_enabled():
    return bool(
        os.environ.get("DIFFGUARD_URL", "").strip()
        and os.environ.get("DIFFGUARD_TOKEN", "").strip()
    )


def sanitize_text(value, secrets=None, max_chars=2000):
    text = "" if value is None else str(value)
    for secret in secrets or []:
        if isinstance(secret, str) and secret:
            text = text.replace(secret, "[redacted]")
    text = _AUTH_HEADER_TEXT_RE.sub(r"\1[redacted]", text)
    text = _SENSITIVE_URL_TEXT_RE.sub("[redacted-url]", text)
    text = _CREDENTIAL_ASSIGNMENT_TEXT_RE.sub(r"\1[redacted]", text)
    text = _TOKEN_FORMAT_TEXT_RE.sub("[redacted]", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_TEXT_RE.sub("", text).strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "\n...[truncated]"
    return text


def safe_command(command, secrets=None):
    if isinstance(command, (list, tuple)):
        raw = " ".join(str(part) for part in command)
    elif isinstance(command, str):
        raw = command
    else:
        return None
    cleaned = sanitize_text(raw, secrets, 300)
    return cleaned or None


def _autofix_file_path():
    value = os.environ.get("DIFFGUARD_AUTOFIX_FILE", "").strip()
    if value:
        return value
    report_path = _report_file_path()
    if report_path:
        return f"{report_path}.autofix.json"
    return None


def read_autofix_state():
    path = _autofix_file_path()
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            state = json.load(handle)
    except (OSError, ValueError):
        return None
    return state if isinstance(state, dict) else None


def write_autofix_state(autofix):
    path = _autofix_file_path()
    if not path or not isinstance(autofix, dict):
        return None
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(autofix, handle, ensure_ascii=True)
    os.replace(temporary, path)
    return path


def read_review_autofix_metadata():
    path = _report_file_path()
    if not path:
        return None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            state = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict):
        return None
    autofix = state.get("autofix")
    return autofix if isinstance(autofix, dict) else None


def build_autofix_payload(autofix):
    if not isinstance(autofix, dict):
        raise DiffGuardReportError("Auto-Fix report state is invalid.")
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    pr_number = _env_int("PR_NUMBER")
    head_sha = _resolve_head_sha(None)
    run_id = _env_int("GITHUB_RUN_ID")
    attempt = _env_int("GITHUB_RUN_ATTEMPT", 1)
    if not repo or pr_number is None or head_sha is None or run_id is None:
        raise DiffGuardReportError("DiffGuard reporting metadata is incomplete.")
    payload = {
        "version": 1,
        "repository": {"fullName": repo},
        "pullRequest": {"number": pr_number, "headSha": head_sha},
        "workflowRun": {"id": run_id, "attempt": attempt},
        "autofix": autofix,
    }
    repo_id = _env_int("DIFFGUARD_REPOSITORY_ID")
    if repo_id is not None:
        payload["repository"]["id"] = repo_id
    return payload


def publish_autofix_state(autofix, secrets=None):
    if not isinstance(autofix, dict):
        return None
    try:
        write_autofix_state(autofix)
    except OSError:
        print("DiffGuard auto-fix state could not be saved.")
    if not reporting_enabled():
        return None
    try:
        payload = build_autofix_payload(autofix)
        return send_report(payload, event="autofix")
    except Exception as exc:
        message = sanitize_text(str(exc), secrets, 300) or type(exc).__name__
        print(f"DiffGuard auto-fix reporting failed: {message}")
        return None


def write_result_state(
    *,
    status,
    head_sha=None,
    pr_info=None,
    summary=None,
    findings=None,
    error=None,
    autofix=None,
):
    path = _report_file_path()
    if not path:
        return
    state = {
        "status": status,
        "headSha": _resolve_head_sha(head_sha),
        "pullRequest": {
            "title": pr_info.get("title") if isinstance(pr_info, dict) else None,
            "state": _pr_state(pr_info),
            "url": (
                pr_info.get("html_url")
                if isinstance(pr_info, dict)
                else None
            ),
        },
        "summary": summary,
        "findings": map_findings(findings or []),
        "error": error,
    }
    if isinstance(autofix, dict):
        state["autofix"] = autofix
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(state, handle, ensure_ascii=True)
    os.replace(tmp_path, path)


def _env_int(name, default=None):
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


def build_payload(state=None, event="result"):
    raw_state = state if isinstance(state, dict) else {}
    status = raw_state.get("status")
    if event == "running":
        status = "running"
    if status not in ("queued", "running", "completed", "failed"):
        status = "failed"
    repo = os.environ.get("GITHUB_REPOSITORY", "").strip()
    pr_number = _env_int("PR_NUMBER")
    head_sha = _resolve_head_sha(raw_state.get("headSha"))
    run_id = _env_int("GITHUB_RUN_ID")
    attempt = _env_int("GITHUB_RUN_ATTEMPT", 1)
    if not repo or pr_number is None or head_sha is None or run_id is None:
        raise DiffGuardReportError("DiffGuard reporting metadata is incomplete.")
    pr_meta = (
        raw_state.get("pullRequest")
        if isinstance(raw_state.get("pullRequest"), dict)
        else {}
    )
    title = (
        pr_meta.get("title")
        or os.environ.get("PR_TITLE", "").strip()
        or f"Pull request #{pr_number}"
    )
    pr_state = pr_meta.get("state")
    if pr_state not in ("open", "closed", "merged"):
        pr_state = "open"
    workflow_status = {
        "queued": "queued",
        "running": "in_progress",
        "completed": "completed",
        "failed": "completed",
    }[status]
    error = raw_state.get("error") if isinstance(raw_state.get("error"), dict) else None
    conclusion = None
    if status == "completed":
        conclusion = "success"
    elif status == "failed":
        code = error.get("code") if isinstance(error, dict) else None
        if code == "cancelled":
            conclusion = "cancelled"
        elif code == "timeout":
            conclusion = "timed_out"
        else:
            conclusion = "failure"
    summary = raw_state.get("summary")
    if status == "completed" and (
        not isinstance(summary, str) or not summary.strip()
    ):
        summary = "Review completed."
    findings = raw_state.get("findings") if status == "completed" else []
    if not isinstance(findings, list):
        findings = []
    payload = {
        "version": 1,
        "status": status,
        "repository": {"fullName": repo},
        "pullRequest": {
            "number": pr_number,
            "title": title,
            "headSha": head_sha,
            "state": pr_state,
        },
        "workflowRun": {
            "id": run_id,
            "attempt": attempt,
            "name": os.environ.get("GITHUB_WORKFLOW", "").strip() or None,
            "status": workflow_status,
            "conclusion": conclusion,
        },
        "summary": summary if isinstance(summary, str) and summary.strip() else None,
        "findings": findings,
    }
    repo_id = _env_int("DIFFGUARD_REPOSITORY_ID")
    if repo_id is not None:
        payload["repository"]["id"] = repo_id
    if status == "failed":
        message = "The review step failed."
        code = "workflow_failed"
        if isinstance(error, dict):
            if isinstance(error.get("message"), str) and error["message"].strip():
                message = error["message"].strip()
            if isinstance(error.get("code"), str) and error["code"].strip():
                code = error["code"].strip()
        payload["error"] = {"code": code, "message": message}
    autofix = raw_state.get("autofix")
    if isinstance(autofix, dict):
        payload["autofix"] = autofix
    return payload


def _delivery_id(payload, event):
    run_id = payload["workflowRun"]["id"]
    attempt = payload["workflowRun"]["attempt"]
    label = "running" if event == "running" else payload["status"]
    head = payload["pullRequest"]["headSha"]
    return f"gha:{run_id}:{attempt}:{label}:{head[:16]}"


def _autofix_delivery_id(payload):
    run_id = payload["workflowRun"]["id"]
    attempt = payload["workflowRun"]["attempt"]
    head = payload["pullRequest"]["headSha"]
    canonical = json.dumps(
        payload.get("autofix"),
        ensure_ascii=True,
        separators=(",", ":"),
        sort_keys=True,
    )
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]
    return f"gha:{run_id}:{attempt}:autofix:{head[:16]}:{digest}"


def _endpoint(base_url, event="result"):
    parsed = urlparse(base_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise DiffGuardReportError("DIFFGUARD_URL must be an http or https URL.")
    path = (
        "/api/v1/action/autofix"
        if event == "autofix"
        else "/api/v1/action/results"
    )
    return f"{base_url.strip().rstrip('/')}{path}"


def send_report(payload, event="result"):
    base_url = os.environ.get("DIFFGUARD_URL", "").strip()
    token = os.environ.get("DIFFGUARD_TOKEN", "").strip()
    if not base_url or not token:
        return None
    key_id, secret = parse_credential(token)
    raw_body = json.dumps(
        payload, ensure_ascii=True, separators=(",", ":"), sort_keys=True
    )
    timestamp = str(int(time.time()))
    delivery_id = (
        _autofix_delivery_id(payload)
        if event == "autofix"
        else _delivery_id(payload, event)
    )
    signature = hmac.new(
        secret.encode("utf-8"),
        f"{timestamp}\n{delivery_id}\n{raw_body}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    headers = {
        "Content-Type": "application/json",
        "X-DiffGuard-Key-Id": key_id,
        "X-DiffGuard-Timestamp": timestamp,
        "X-DiffGuard-Delivery": delivery_id,
        "X-DiffGuard-Signature": f"sha256={signature}",
    }
    try:
        response = requests.post(
            _endpoint(base_url, event),
            data=raw_body.encode("utf-8"),
            headers=headers,
            timeout=30,
        )
    except requests.RequestException:
        raise DiffGuardReportError(
            "DiffGuard request failed (transport error)."
        ) from None
    if response.status_code not in (200, 201):
        detail = ""
        try:
            body = response.json()
            if isinstance(body, dict) and isinstance(body.get("error"), str):
                detail = f" {body['error']}"
        except ValueError:
            pass
        raise DiffGuardReportError(
            f"DiffGuard rejected the result (HTTP {response.status_code}).{detail}"
        )
    try:
        body = response.json()
    except ValueError:
        body = {}
    review_id = body.get("reviewId") if isinstance(body, dict) else None
    print(
        "DiffGuard report accepted"
        + (f" for review {review_id}" if review_id else "")
        + "."
    )
    return body if isinstance(body, dict) else {}


def run(event="result"):
    if not reporting_enabled():
        return 0
    if event == "autofix":
        autofix_state = read_autofix_state()
        if not isinstance(autofix_state, dict):
            autofix_state = read_review_autofix_metadata()
        if not isinstance(autofix_state, dict):
            raise DiffGuardReportError("Auto-Fix report state is missing.")
        payload = build_autofix_payload(autofix_state)
        send_report(payload, event="autofix")
        return 0
    state = None
    if event != "running":
        path = _report_file_path()
        if path:
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    state = json.load(handle)
            except FileNotFoundError:
                state = None
            except (OSError, ValueError):
                raise DiffGuardReportError(
                    "The saved review result could not be read."
                ) from None
        outcome = os.environ.get("REVIEW_OUTCOME", "").strip()
        if not isinstance(state, dict):
            code = (
                "cancelled"
                if outcome in ("cancelled", "canceled")
                else "workflow_failed"
            )
            state = {
                "status": "failed",
                "error": {
                    "code": code,
                    "message": (
                        "Workflow run was cancelled."
                        if code == "cancelled"
                        else "The review step did not report a result."
                    ),
                },
            }
        autofix_state = read_autofix_state()
        if isinstance(autofix_state, dict):
            state["autofix"] = autofix_state
    payload = build_payload(state, event=event)
    send_report(payload, event=event)
    return 0


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    event = "result"
    if "--event" in args:
        index = args.index("--event")
        if index + 1 >= len(args):
            raise DiffGuardReportError("--event requires a value.")
        event = args[index + 1]
    if event not in ("running", "result", "autofix"):
        raise DiffGuardReportError("Unsupported report event.")
    try:
        return run(event)
    except DiffGuardReportError as exc:
        print(f"DiffGuard reporting failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
