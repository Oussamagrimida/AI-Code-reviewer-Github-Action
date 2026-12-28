"""
Entry point run by the GitHub Action on every pull_request event.
"""

import os
import re
import sys
import time
import uuid
from collections.abc import Mapping

import requests

import diffguard_report
import llm_review
from autofix_contract import (
    AUTOFIX_MIN_CONFIDENCE,
    build_autofix_findings,
    describe_autofix_findings,
    serialize_autofix_findings,
    summarize_autofix_exclusions,
)

GITHUB_API = "https://api.github.com"
RETRYABLE_GITHUB_STATUSES = {429, 500, 502, 503, 504}


class GitHubAPIError(RuntimeError):
    """Raised when a GitHub API operation fails."""


class GitHubMetadataError(ValueError):
    """Raised when GitHub returns unusable pull request data."""


def _github_retry_delay(response, attempt, default_delay):
    headers = getattr(response, "headers", {})
    retry_after = (
        headers.get("Retry-After")
        if isinstance(headers, Mapping)
        else None
    )
    try:
        return min(60, max(0, int(retry_after)))
    except (TypeError, ValueError):
        return default_delay * (attempt + 1)


def _is_github_rate_limited(response) -> bool:
    headers = getattr(response, "headers", {})
    return (
        response.status_code == 429
        or (
            response.status_code == 403
            and isinstance(headers, Mapping)
            and headers.get("X-RateLimit-Remaining") == "0"
        )
    )


def gh_headers(token: str) -> dict:
    return {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }


def github_get_with_retry(
    url: str,
    headers: dict,
    params: dict | None = None,
    timeout: int = 30,
    max_attempts: int = 4,
    retry_delay: int = 5,
):
    for attempt in range(max_attempts):
        try:
            resp = requests.get(
                url,
                headers=headers,
                params=params,
                timeout=timeout,
            )
        except requests.Timeout:
            if attempt == max_attempts - 1:
                raise GitHubAPIError(
                    "GitHub API request timed out after retries."
                ) from None
            time.sleep(retry_delay * (attempt + 1))
            continue
        except requests.ConnectionError:
            if attempt == max_attempts - 1:
                raise GitHubAPIError(
                    "GitHub API connection failed after retries."
                ) from None
            time.sleep(retry_delay * (attempt + 1))
            continue
        except requests.RequestException:
            if attempt == max_attempts - 1:
                raise GitHubAPIError(
                    "GitHub API transport failed after retries."
                ) from None
            time.sleep(retry_delay * (attempt + 1))
            continue

        rate_limited = _is_github_rate_limited(resp)
        if (
            resp.status_code in RETRYABLE_GITHUB_STATUSES
            or rate_limited
        ):
            if attempt == max_attempts - 1:
                reason = (
                    "rate limit persisted"
                    if rate_limited
                    else "request failed"
                )
                raise GitHubAPIError(
                    f"GitHub API {reason} after retries "
                    f"(HTTP {resp.status_code})."
                )
            time.sleep(
                _github_retry_delay(resp, attempt, retry_delay)
            )
            continue

        if resp.status_code >= 400:
            raise GitHubAPIError(
                f"GitHub API request failed (HTTP {resp.status_code})."
            )

        return resp

    raise RuntimeError("GitHub GET request failed unexpectedly")


def _validate_pr_identifiers(repo: str, pr_number: str):
    if (
        not isinstance(repo, str)
        or re.fullmatch(
            r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",
            repo,
        ) is None
    ):
        raise GitHubMetadataError(
            "GITHUB_REPOSITORY must be in owner/repository format."
        )
    if (
        not isinstance(pr_number, str)
        or re.fullmatch(r"[1-9]\d*", pr_number) is None
    ):
        raise GitHubMetadataError("PR_NUMBER must be a positive integer.")


def get_pr_info(repo: str, pr_number: str, token: str) -> dict:
    _validate_pr_identifiers(repo, pr_number)
    url = f"{GITHUB_API}/repos/{repo}/pulls/{pr_number}"

    resp = github_get_with_retry(
        url,
        headers=gh_headers(token),
        timeout=30,
    )
    try:
        data = resp.json()
    except ValueError:
        raise GitHubMetadataError(
            "GitHub returned invalid JSON for pull request metadata."
        ) from None
    if not isinstance(data, dict):
        raise GitHubMetadataError(
            "GitHub returned invalid pull request metadata."
        )
    head = data.get("head")
    sha = head.get("sha") if isinstance(head, dict) else None
    if (
        not isinstance(sha, str)
        or re.fullmatch(r"[0-9a-fA-F]{40}", sha) is None
    ):
        raise GitHubMetadataError(
            "GitHub pull request metadata is missing a valid head SHA."
        )
    return data


def get_changed_files(
    repo: str,
    pr_number: str,
    token: str,
) -> list:
    _validate_pr_identifiers(repo, pr_number)
    url = f"{GITHUB_API}/repos/{repo}/pulls/{pr_number}/files"

    files = []
    page = 1
    max_pages = 30

    while page <= max_pages:
        resp = github_get_with_retry(
            url,
            headers=gh_headers(token),
            params={
                "per_page": 100,
                "page": page,
            },
            timeout=30,
        )

        try:
            batch = resp.json()
        except ValueError:
            raise GitHubMetadataError(
                "GitHub returned invalid JSON for the changed-file list."
            ) from None

        if not batch:
            break
        if not isinstance(batch, list):
            raise GitHubMetadataError(
                "GitHub returned an invalid changed-file list."
            )

        for file in batch:
            if not isinstance(file, dict):
                raise GitHubMetadataError(
                    "GitHub returned invalid changed-file metadata."
                )
            path = file.get("filename")
            patch = file.get("patch", "")
            if (
                not isinstance(path, str)
                or not path
                or (patch is not None and not isinstance(patch, str))
            ):
                raise GitHubMetadataError(
                    "GitHub returned invalid changed-file metadata."
                )
            files.append({"path": path, "patch": patch or ""})
        page += 1

    return files


def _is_inline_comment_validation_error(response) -> bool:
    json_method = getattr(response, "json", None)
    if not callable(json_method):
        return False

    try:
        error_data = json_method()
    except ValueError:
        return False

    if not isinstance(error_data, dict):
        return False

    errors = error_data.get("errors")
    if not isinstance(errors, list):
        return False

    inline_comment_fields = {
        "line",
        "path",
        "position",
        "side",
        "subject_type",
    }

    return any(
        isinstance(error, dict)
        and error.get("resource") == "PullRequestReviewComment"
        and isinstance(error.get("field"), str)
        and error["field"] in inline_comment_fields
        for error in errors
    )


def _post_github_review(url: str, headers: dict, payload: dict):
    for attempt in range(3):
        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=30,
            )
        except requests.Timeout:
            raise GitHubAPIError(
                "GitHub review publication timed out; the submission outcome "
                "may be uncertain. Check the pull request before rerunning."
            ) from None
        except requests.ConnectionError:
            raise GitHubAPIError(
                "GitHub review publication lost its connection; the submission "
                "outcome may be uncertain. Check the pull request before rerunning."
            ) from None
        except requests.RequestException:
            raise GitHubAPIError(
                "GitHub review publication encountered a transport failure."
            ) from None

        rate_limited = _is_github_rate_limited(response)
        if not rate_limited or attempt == 2:
            return response
        time.sleep(_github_retry_delay(response, attempt, 5))

    raise GitHubAPIError("GitHub review publication failed unexpectedly.")


def _issue_diff_location(issue: dict) -> tuple[str, int]:
    diff_side = issue.get("diff_side")
    side = diff_side if diff_side in ("LEFT", "RIGHT") else "RIGHT"
    diff_line = issue.get("diff_line")
    if isinstance(diff_line, int) and not isinstance(diff_line, bool):
        return side, diff_line
    return side, issue["line"]


def post_review(
    repo: str,
    pr_number: str,
    token: str,
    commit_id: str,
    review: dict,
):
    valid_comments = []

    for issue in review.get("issues", []):
        side, diff_line = _issue_diff_location(issue)
        valid_comments.append(
            {
                "path": issue["path"],
                "line": diff_line,
                "side": side,
                "body": (
                    f"**[{issue.get('severity', 'info').upper()} · "
                    f"{issue.get('category', 'unknown')} · "
                    f"{issue.get('confidence', 0):.0%} confidence]** "
                    f"{issue['body']}"
                ),
            }
        )

    body = (
        "### 🤖 Automated review\n\n"
        f"{review.get('summary', 'Automated review completed.')}"
    )

    url = (
        f"{GITHUB_API}/repos/{repo}/pulls/"
        f"{pr_number}/reviews"
    )

    payload = {
        "commit_id": commit_id,
        "body": body,
        "event": "COMMENT",
        "comments": valid_comments,
    }
    resp = _post_github_review(
        url,
        gh_headers(token),
        payload,
    )

    if (
        resp.status_code in (400, 422)
        and valid_comments
        and _is_inline_comment_validation_error(resp)
    ):
        print(
            f"Inline comments rejected ({resp.status_code}), "
            "falling back to summary-only."
        )

        fallback_notes = []
        for issue in review.get("issues", []):
            side, diff_line = _issue_diff_location(issue)
            side_suffix = " (LEFT)" if side == "LEFT" else ""
            fallback_notes.append(
                f"- **{issue['path']}:{diff_line}{side_suffix}** "
                f"[{issue.get('severity', 'info').upper()} · "
                f"{issue.get('category', 'unknown')} · "
                f"{issue.get('confidence', 0):.0%}] "
                f"{issue['body']}"
            )

        body += (
            "\n\n**Flagged issues:**\n"
            + "\n".join(fallback_notes)
        )

        payload = {
            "commit_id": commit_id,
            "body": body,
            "event": "COMMENT",
            "comments": [],
        }

        resp = _post_github_review(
            url,
            gh_headers(token),
            payload,
        )
    if resp.status_code >= 400:
        if _is_github_rate_limited(resp):
            raise GitHubAPIError(
                "GitHub review publication was rate limited "
                f"(HTTP {resp.status_code})."
            )
        raise GitHubAPIError(
            f"GitHub review publication failed (HTTP {resp.status_code})."
        )

    posted_inline_comments = len(payload["comments"])

    print(
        f"Review posted: "
        f"{posted_inline_comments} inline comment(s)."
    )


def write_github_outputs(review: dict):
    """
    Expose validated review results to the optional
    auto-fix step through GitHub Actions outputs.
    """

    issues = review.get("issues", [])
    fixable = build_autofix_findings(issues)
    if issues:
        exclusion_summary = summarize_autofix_exclusions(issues)
        if exclusion_summary["excluded"]:
            reasons = ", ".join(
                f"{key}={value}"
                for key, value in exclusion_summary.items()
                if key not in ("eligible", "excluded") and value
            )
            print(
                f"Auto-fix eligibility: {exclusion_summary['eligible']} eligible, "
                f"{exclusion_summary['excluded']} excluded "
                f"(threshold confidence >= {AUTOFIX_MIN_CONFIDENCE:.2f}; {reasons})."
            )

    gh_output_path = os.environ.get("GITHUB_OUTPUT")

    if not gh_output_path:
        return

    summary = "\n".join(
        (
            f"- {issue['path']}:{_issue_diff_location(issue)[1]}"
            f"{' (LEFT)' if _issue_diff_location(issue)[0] == 'LEFT' else ''} "
            f"[{issue.get('category', 'unknown')}] "
            f"[{issue.get('severity', 'info')}] "
            f"[{issue.get('confidence', 0):.0%}] "
            f"{' '.join(issue['body'].splitlines())}"
        )
        for issue in fixable
    )

    delimiter = f"EOF_{uuid.uuid4().hex}"

    while delimiter in summary:
        delimiter = f"EOF_{uuid.uuid4().hex}"

    with open(
        gh_output_path,
        "a",
        encoding="utf-8",
    ) as f:
        f.write(
            f"has_bugs={'true' if fixable else 'false'}\n"
        )
        f.write(
            "autofix_findings="
            f"{serialize_autofix_findings(fixable)}\n"
        )

        f.write(f"issues_summary<<{delimiter}\n")
        f.write(summary)
        f.write(f"\n{delimiter}\n")



def _autofix_enabled():
    return os.environ.get("ENABLE_AUTOFIX", "").strip().lower() in (
        "true",
        "1",
        "yes",
    )


def _autofix_metadata(issues):
    """Summarize Auto-Fix eligibility for optional DiffGuard reporting.

    Counts and references only. No finding text is included.
    """
    enabled = _autofix_enabled()
    try:
        described = (
            describe_autofix_findings(issues)
            if isinstance(issues, list)
            else {"eligible": [], "excluded": []}
        )
    except Exception:
        described = {"eligible": [], "excluded": []}
    eligible = described.get("eligible") or []
    excluded = described.get("excluded") or []
    reasons = {}
    for item in excluded:
        reason = item.get("reason")
        if isinstance(reason, str) and reason:
            reasons[reason] = reasons.get(reason, 0) + 1
    status = (
        "disabled"
        if not enabled
        else ("not_eligible" if not eligible else "running")
    )
    max_attempts = None
    raw_max = os.environ.get("AUTOFIX_MAX_ATTEMPTS", "").strip()
    if raw_max.isdigit() and 1 <= int(raw_max) <= 5:
        max_attempts = int(raw_max)
    return {
        "enabled": enabled,
        "status": status,
        "maxAttempts": max_attempts,
        "eligibleCount": len(eligible),
        "excludedCount": len(excluded),
        "exclusionReasons": reasons,
        "eligibleFindings": eligible,
        "excludedFindings": excluded,
        "attempts": [],
        "startedAt": None,
        "completedAt": None,
        "failureReason": None,
    }


def main():
    repo = os.environ.get("GITHUB_REPOSITORY", "")
    pr_number = os.environ.get("PR_NUMBER", "")
    token = os.environ.get("GITHUB_TOKEN", "")
    _validate_pr_identifiers(repo, pr_number)
    if not token:
        raise GitHubMetadataError("GITHUB_TOKEN is not configured.")

    print(
        f"Reviewing {repo} PR #{pr_number}..."
    )

    pr_info = get_pr_info(
        repo,
        pr_number,
        token,
    )

    commit_id = pr_info["head"]["sha"]

    files = get_changed_files(
        repo,
        pr_number,
        token,
    )

    if not files:
        summary = (
            "No changed files were returned by GitHub; review skipped."
        )
        print(summary)
        write_github_outputs({"issues": []})
        diffguard_report.write_result_state(
            status="completed",
            head_sha=commit_id,
            pr_info=pr_info,
            summary=summary,
            findings=[],
            autofix=_autofix_metadata([]),
        )
        return

    reviewable_files = [
        file for file in files
        if isinstance(file.get("patch"), str) and file["patch"].strip()
    ]
    if not reviewable_files:
        summary = (
            "Changed files contained no reviewable diff; review skipped."
        )
        print(
            "Changed files were returned, but none contained a reviewable "
            "diff; skipping model review."
        )
        write_github_outputs({"issues": []})
        diffguard_report.write_result_state(
            status="completed",
            head_sha=commit_id,
            pr_info=pr_info,
            summary=summary,
            findings=[],
            autofix=_autofix_metadata([]),
        )
        return

    print(
        f"Reviewing {len(reviewable_files)} changed file(s)..."
    )

    review_result = llm_review.review_diff(reviewable_files)

    latest_pr_info = get_pr_info(
        repo,
        pr_number,
        token,
    )

    latest_commit_id = latest_pr_info["head"]["sha"]

    if latest_commit_id != commit_id:
        message = "PR head changed during review; review skipped."
        print(
            "PR head changed during review. "
            "Skipping review."
        )
        write_github_outputs({"issues": []})
        diffguard_report.write_result_state(
            status="failed",
            head_sha=commit_id,
            pr_info=pr_info,
            error={"code": "head_changed", "message": message},
            findings=[],
            autofix=_autofix_metadata([]),
        )
        return

    if not review_result["issues"]:
        print(
            "No valid findings remain after validation; "
            "skipping review publication and auto-fix."
        )
        write_github_outputs(review_result)
        diffguard_report.write_result_state(
            status="completed",
            head_sha=commit_id,
            pr_info=pr_info,
            summary=review_result.get("summary") or "No issues found.",
            findings=[],
            autofix=_autofix_metadata([]),
        )
        return

    print(
        f"Found {len(review_result.get('issues', []))} "
        "issue(s). Posting review..."
    )

    post_review(
        repo,
        pr_number,
        token,
        commit_id,
        review_result,
    )

    write_github_outputs(review_result)
    diffguard_report.write_result_state(
        status="completed",
        head_sha=commit_id,
        pr_info=pr_info,
        summary=review_result.get("summary") or "Review completed.",
        findings=review_result.get("issues", []),
        autofix=_autofix_metadata(review_result.get("issues", [])),
    )



def _record_report_failure(code, message):
    try:
        diffguard_report.write_result_state(
            status="failed",
            error={"code": code, "message": message},
            autofix=_autofix_metadata([]),
        )
    except Exception as exc:
        print(
            f"Could not write DiffGuard report state ({type(exc).__name__}).",
            file=sys.stderr,
        )


def run():
    try:
        main()

    except llm_review.ReviewValidationError as e:
        _record_report_failure("review_validation", str(e))
        print(
            f"Invalid NVIDIA model output: {e}",
            file=sys.stderr,
        )
        sys.exit(1)

    except llm_review.NVIDIAAPIError as e:
        message = str(e)
        lower_message = message.lower()
        code = (
            "timeout"
            if "timeout" in lower_message or "timed out" in lower_message
            else "nvidia_api"
        )
        _record_report_failure(code, message)
        print(
            f"NVIDIA API failure: {e}",
            file=sys.stderr,
        )
        sys.exit(1)

    except GitHubMetadataError as e:
        _record_report_failure("github_metadata", str(e))
        print(
            f"Invalid pull request metadata: {e}",
            file=sys.stderr,
        )
        sys.exit(1)

    except GitHubAPIError as e:
        message = str(e)
        lower_message = message.lower()
        code = (
            "timeout"
            if "timeout" in lower_message or "timed out" in lower_message
            else "github_api"
        )
        _record_report_failure(code, message)
        print(
            f"GitHub API failure: {e}",
            file=sys.stderr,
        )
        sys.exit(1)

    except KeyboardInterrupt:
        _record_report_failure("cancelled", "Workflow run was cancelled.")
        print("Review cancelled.", file=sys.stderr)
        sys.exit(130)

    except Exception as e:
        message = (
            f"Review failed due to an internal error "
            f"({type(e).__name__})."
        )
        _record_report_failure("internal", message)
        print(
            f"Review failed due to an internal error "
            f"({type(e).__name__}).",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    run()