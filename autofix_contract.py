"""Shared, validated finding contract for the review and auto-fix steps."""

import hashlib
import json
import os
import re


AUTOFIX_MIN_CONFIDENCE = 0.8
_AUTOFIX_CATEGORIES = {
    "correctness",
    "security",
    "performance",
    "concurrency",
    "resource_management",
    "error_handling",
    "edge_case",
}
_AUTOFIX_SEVERITIES = {"critical", "high", "medium"}
_REVIEW_ISSUE_FIELD_ORDER = (
    "path",
    "line",
    "category",
    "severity",
    "confidence",
    "body",
    "explanation",
    "impact",
    "remediation",
)
_REVIEW_ISSUE_FIELDS = set(_REVIEW_ISSUE_FIELD_ORDER)
_CONTRACT_FIELDS = _REVIEW_ISSUE_FIELDS | {"id", "fixable"}
_LEFT_CONTRACT_FIELDS = (_REVIEW_ISSUE_FIELDS - {"line"}) | {
    "diff_side",
    "diff_line",
    "id",
    "fixable",
}
_MAX_CONTRACT_BYTES = 1024 * 1024


class FindingContractError(ValueError):
    """Raised when the reviewer-to-fixer finding contract is invalid."""


def is_authorized_path(path: str, root_dir: str = None) -> bool:
    if not isinstance(path, str) or not path or "\x00" in path:
        return False
    if path.startswith(("/", "\\")) or "\\" in path:
        return False

    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return False
    if os.name == "nt" and any(":" in part for part in parts):
        return False
    if any(part.casefold() in (".git", ".github") for part in parts):
        return False

    workspace = os.path.realpath(root_dir or os.getcwd())
    current = workspace
    for part in parts:
        current = os.path.join(current, part)
        if os.path.islink(current):
            return False
    candidate = os.path.realpath(os.path.join(workspace, *parts))
    try:
        return os.path.commonpath((workspace, candidate)) == workspace
    except ValueError:
        return False


def _target_file_exists(path: str, root_dir: str = None) -> bool:
    if not is_authorized_path(path, root_dir):
        return False
    workspace = os.path.realpath(
        root_dir or os.environ.get("GITHUB_WORKSPACE") or os.getcwd()
    )
    candidate = os.path.realpath(os.path.join(workspace, *path.split("/")))
    return os.path.isfile(candidate)


def _finding_id(issue: dict) -> str:
    if issue.get("diff_side") == "LEFT":
        identity_items = [
            issue["path"],
            "LEFT",
            issue["diff_line"],
            issue["category"],
            issue["explanation"],
        ]
    else:
        identity_items = [
            issue["path"],
            issue["line"],
            issue["category"],
            issue["explanation"],
        ]
    identity = json.dumps(
        identity_items,
        ensure_ascii=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:16]
    return f"finding-{digest}"


def _classify_finding_eligibility(
    issue,
    root_dir: str = None,
    check_path: bool = True,
) -> str | None:
    """Return None if ``issue`` is eligible for Auto-Fix, or its exclusion reason."""
    if not isinstance(issue, dict):
        return "invalid_shape"
    diff_side = issue.get("diff_side")
    if diff_side is not None and diff_side not in ("LEFT", "RIGHT"):
        return "ineligible_side"
    category = issue.get("category")
    severity = issue.get("severity")
    confidence = issue.get("confidence")
    if not isinstance(category, str) or category not in _AUTOFIX_CATEGORIES:
        return "ineligible_category"
    if not isinstance(severity, str) or severity not in _AUTOFIX_SEVERITIES:
        return "ineligible_severity"

    if diff_side == "LEFT":
        diff_line = issue.get("diff_line")
        valid_loc = (
            isinstance(diff_line, int)
            and not isinstance(diff_line, bool)
            and diff_line > 0
        )
    else:
        line = issue.get("line")
        valid_loc = (
            isinstance(line, int)
            and not isinstance(line, bool)
            and line > 0
        )

    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not (0 <= confidence <= 1)
        or not valid_loc
        or not all(
            isinstance(issue.get(field), str) and issue[field].strip()
            for field in ("path", "body", "explanation", "remediation")
        )
        or not isinstance(issue.get("impact"), str)
    ):
        return "invalid_shape"
    if confidence < AUTOFIX_MIN_CONFIDENCE:
        return "below_confidence"
    if check_path:
        if not is_authorized_path(issue["path"], root_dir):
            return "unauthorized_path"
        if diff_side == "LEFT" and not _target_file_exists(issue["path"], root_dir):
            return "ineligible_side"
    return None


def _is_fixable_finding(issue: dict) -> bool:
    return _classify_finding_eligibility(issue, check_path=False) is None


def summarize_autofix_exclusions(issues: list, root_dir: str = None) -> dict:
    """Count why review findings are eligible or excluded from Auto-Fix.

    Does not inspect or return finding text, so the summary is safe to log.
    """
    if not isinstance(issues, list):
        raise FindingContractError("validated findings must be an array")

    counts = {
        "eligible": 0,
        "excluded": 0,
        "below_confidence": 0,
        "ineligible_category": 0,
        "ineligible_severity": 0,
        "ineligible_side": 0,
        "unauthorized_path": 0,
        "invalid_shape": 0,
    }
    for issue in issues:
        reason = _classify_finding_eligibility(issue, root_dir=root_dir)
        if reason is None:
            counts["eligible"] += 1
        else:
            counts["excluded"] += 1
            counts[reason] += 1
    return counts


def _stable_reference(issue, reason: str):
    """Return a stable finding reference for any issue, or None if unusable."""
    if not isinstance(issue, dict):
        return None
    path = issue.get("path") if isinstance(issue.get("path"), str) else None
    if not path:
        return None
    identity = [
        path,
        issue.get("diff_side") if isinstance(issue.get("diff_side"), str) else None,
        issue.get("line") if isinstance(issue.get("line"), int) and not isinstance(issue.get("line"), bool) else None,
        issue.get("diff_line") if isinstance(issue.get("diff_line"), int) and not isinstance(issue.get("diff_line"), bool) else None,
        issue.get("category") if isinstance(issue.get("category"), str) else None,
        issue.get("severity") if isinstance(issue.get("severity"), str) else None,
        issue.get("confidence") if isinstance(issue.get("confidence"), (int, float)) and not isinstance(issue.get("confidence"), bool) else None,
        issue.get("explanation") if isinstance(issue.get("explanation"), str) else None,
        issue.get("body") if isinstance(issue.get("body"), str) else None,
        reason,
    ]
    encoded = json.dumps(identity, ensure_ascii=True, separators=(",", ":"))
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()[:16]
    return f"finding-{digest}"


def _safe_reference_path(path):
    if not isinstance(path, str) or not path:
        return None
    if path.startswith(("/", "\\")) or "\\" in path or "\x00" in path:
        return None
    parts = path.split("/")
    if any(part in ("", ".", "..") for part in parts):
        return None
    return path


def describe_autofix_findings(issues: list, root_dir: str = None) -> dict:
    """Return stable references and exclusion reasons for review findings.

    The result is safe to send to DiffGuard: it contains references, paths,
    categories, severities, confidence and exclusion reason keys only.
    """
    if not isinstance(issues, list):
        raise FindingContractError("validated findings must be an array")
    eligible = []
    excluded = []
    for issue in issues:
        reason = _classify_finding_eligibility(issue, root_dir=root_dir)
        if reason is None:
            if issue.get("diff_side") == "LEFT":
                finding = {
                    field: issue[field]
                    for field in _REVIEW_ISSUE_FIELD_ORDER
                    if field != "line"
                }
                finding["diff_side"] = "LEFT"
                finding["diff_line"] = issue["diff_line"]
            else:
                finding = {field: issue[field] for field in _REVIEW_ISSUE_FIELD_ORDER}
            finding["id"] = _finding_id(finding)
            raw_line = issue.get("line")
            if not isinstance(raw_line, int) or isinstance(raw_line, bool) or raw_line < 1:
                raw_line = issue.get("diff_line")
            line = raw_line if isinstance(raw_line, int) and not isinstance(raw_line, bool) and raw_line > 0 else None
            eligible.append(
                {
                    "key": finding["id"],
                    "path": issue["path"],
                    "line": line,
                    "category": issue["category"],
                    "severity": issue["severity"],
                    "confidence": float(issue["confidence"]),
                }
            )
        else:
            raw_line = issue.get("line") if isinstance(issue, dict) else None
            if not isinstance(raw_line, int) or isinstance(raw_line, bool) or raw_line < 1:
                raw_line = issue.get("diff_line") if isinstance(issue, dict) else None
            line = raw_line if isinstance(raw_line, int) and not isinstance(raw_line, bool) and raw_line > 0 else None
            category = issue.get("category") if isinstance(issue, dict) else None
            severity = issue.get("severity") if isinstance(issue, dict) else None
            confidence = issue.get("confidence") if isinstance(issue, dict) else None
            excluded.append(
                {
                    "key": _stable_reference(issue, reason),
                    "path": _safe_reference_path(issue.get("path") if isinstance(issue, dict) else None),
                    "line": line,
                    "category": category if category in _AUTOFIX_CATEGORIES else None,
                    "severity": severity if severity in _AUTOFIX_SEVERITIES else None,
                    "confidence": float(confidence)
                    if isinstance(confidence, (int, float))
                    and not isinstance(confidence, bool)
                    and 0 <= confidence <= 1
                    else None,
                    "reason": reason,
                }
            )
    return {"eligible": eligible, "excluded": excluded}


def build_autofix_findings(issues: list, root_dir: str = None) -> list:
    if not isinstance(issues, list):
        raise FindingContractError("validated findings must be an array")

    findings = []
    for issue in issues:
        if _classify_finding_eligibility(issue, root_dir=root_dir) is not None:
            continue
        if issue.get("diff_side") == "LEFT":
            finding = {
                field: issue[field]
                for field in _REVIEW_ISSUE_FIELD_ORDER
                if field != "line"
            }
            finding["diff_side"] = "LEFT"
            finding["diff_line"] = issue["diff_line"]
        else:
            finding = {
                field: issue[field]
                for field in _REVIEW_ISSUE_FIELD_ORDER
            }
        finding["id"] = _finding_id(finding)
        finding["fixable"] = True
        findings.append(finding)
    return findings


def serialize_autofix_findings(findings: list) -> str:
    return json.dumps(findings, ensure_ascii=True, separators=(",", ":"))


def parse_autofix_findings(raw_findings: str, root_dir: str = None) -> list:
    if not isinstance(raw_findings, str) or not raw_findings.strip():
        raise FindingContractError("the validated finding contract is missing")
    if len(raw_findings.encode("utf-8")) > _MAX_CONTRACT_BYTES:
        raise FindingContractError("the validated finding contract is too large")
    try:
        findings = json.loads(raw_findings)
    except (TypeError, json.JSONDecodeError):
        raise FindingContractError("the validated finding contract is invalid") from None
    if not isinstance(findings, list):
        raise FindingContractError("the validated finding contract must be an array")

    validated = []
    seen_ids = set()
    for finding in findings:
        if not isinstance(finding, dict):
            raise FindingContractError("a validated finding has an invalid shape")
        expected_fields = (
            _LEFT_CONTRACT_FIELDS
            if finding.get("diff_side") == "LEFT"
            else _CONTRACT_FIELDS
        )
        if set(finding) != expected_fields:
            raise FindingContractError("a validated finding has an invalid shape")
        if finding.get("fixable") is not True:
            raise FindingContractError("a finding is not marked as fixable")
        if not _is_fixable_finding(finding):
            raise FindingContractError("a finding does not meet fixability requirements")
        if (
            not isinstance(finding.get("id"), str)
            or re.fullmatch(r"finding-[0-9a-f]{16}", finding["id"]) is None
            or finding["id"] != _finding_id(finding)
            or finding["id"] in seen_ids
        ):
            raise FindingContractError("a finding identifier is invalid")
        seen_ids.add(finding["id"])
        if not is_authorized_path(finding["path"], root_dir):
            continue
        if finding.get("diff_side") == "LEFT" and not _target_file_exists(
            finding["path"], root_dir
        ):
            continue
        validated.append(dict(finding))
    return validated
