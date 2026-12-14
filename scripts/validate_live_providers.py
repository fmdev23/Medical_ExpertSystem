"""Kiểm kết nối và quyền thật, chỉ lưu metadata an toàn và lượt tổng hợp."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from math import isfinite
import json
import os
from pathlib import Path
import re
import subprocess

from cloud_api import api_request, official_base
from scripts.live_qa import CompletionBudget, ROOT, credentials, write_record
from semantic_cloud import Candidate, DEEPSEEK, GROQ_MODELS, complete, request_body, token_for


REPOSITORY = "fmdev23/Medical_ExpertSystem"
SMOKE = "Tui ho từ sáng nay. Má tui sốt, còn tui không sốt."
OPENROUTER_PREFER = ("google/gemini-2.5-flash-lite", "google/gemini-3.1-flash-lite",
                    "qwen/qwen3-30b-a3b-instruct-2507", "mistralai/mistral-small-3.2-24b-instruct")
CATALOGUE_BYTES = 6000000


def status(reply):
    return {"http_status": reply.status, "status": reply.failure or "ok",
            "latency_ms": round(reply.latency_ms, 2), "limits": reply.limits or {}}


def _catalogue(provider, token):
    reply = api_request(provider, "/models", token, timeout=8, max_bytes=CATALOGUE_BYTES)
    data = reply.data if isinstance(reply.data, dict) else {}
    return status(reply), {row["id"]: row for row in data.get("data", [])
                           if isinstance(row, dict) and type(row.get("id")) is str}


def _router_options(models, free_only):
    scored = []
    for model, row in models.items():
        if not re.fullmatch(r"[A-Za-z0-9._:/\-]{2,120}", model):
            continue
        params = row.get("supported_parameters", ())
        if not params or not {"structured_outputs", "response_format"} <= set(params):
            continue
        architecture = row.get("architecture") or {}
        if "text" not in architecture.get("input_modalities", []) or "text" not in architecture.get("output_modalities", []):
            continue
        price = row.get("pricing") or {}
        try:
            input_rate, output_rate = (float(price[name]) * 1000000 for name in ("prompt", "completion"))
            fixed_fee = float(price.get("request", 0))
        except (TypeError, ValueError, KeyError):
            continue
        price_ok = all(isfinite(value) and 0 <= value <= 5 for value in (input_rate, output_rate))
        if not price_ok or fixed_fee != 0 or (free_only and input_rate + output_rate > 0):
            continue
        rank = OPENROUTER_PREFER.index(model) if model in OPENROUTER_PREFER else len(OPENROUTER_PREFER)
        if rank == len(OPENROUTER_PREFER) and not model.endswith(":free"):
            # Keep the comparison targeted at multilingual compact instruction models.
            continue
        scored.append((rank, input_rate + output_rate, -float(row.get("created", 0)), model,
                       Candidate("openrouter", model, input_rate, output_rate, True)))
    return [item[-1] for item in sorted(scored)[:2]]


def llm_discovery(provider, budget):
    token = token_for(provider)
    catalogue, models = _catalogue(provider, token)
    results = {"origin": official_base(provider), "catalogue": catalogue,
               "catalogue_count": len(models), "candidates": []}
    if provider == "openrouter":
        account = api_request(provider, "/key", token, timeout=7)
        key_info = (account.data or {}).get("data") or {}
        results["account"] = {**status(account), **{k: key_info[k]
                              for k in ("is_free_tier", "limit", "limit_remaining", "usage")
                              if k in key_info and (key_info[k] is None or type(key_info[k]) in {int, float, bool})}}
        results["auth"] = "authenticated" if not account.failure else account.failure
        free_only = key_info.get("is_free_tier") is True or key_info.get("limit_remaining") == 0
        candidates = _router_options(models, free_only) if not account.failure else []
    elif provider == "groq":
        results["auth"] = "authenticated" if catalogue["status"] == "ok" else catalogue["status"]
        candidates = [Candidate("groq", model, cost[0], cost[1], True, cost[2])
                      for model, cost in GROQ_MODELS.items() if model in models and models[model].get("active", True)]
    else:
        results["auth"] = "authenticated" if catalogue["status"] == "ok" else catalogue["status"]
        candidates = [Candidate("tokenrouter", DEEPSEEK, 0.0, 0.0, False)] if DEEPSEEK in models else []
    results["model_ids"] = sorted(name for name in models if re.fullmatch(r"[A-Za-z0-9_./:\-]{1,125}", name)
                                  and (not token or token not in name))
    for candidate in candidates:
        row = {"candidate": asdict(candidate), "context_length": models[candidate.model].get(
            "context_length", models[candidate.model].get("context_window"))}
        if provider == "openrouter":
            path = "/models/" + candidate.model + "/endpoints"
            endpoints = api_request(provider, path, token, timeout=6, max_bytes=1500000)
            upstream = (endpoints.data or {}).get("data", {}).get("endpoints", [])
            row["routing"] = {**status(endpoints), "upstreams": len(upstream),
                              "schema_capable": sum("structured_outputs" in item.get("supported_parameters", [])
                                                    for item in upstream if isinstance(item, dict))}
        body = request_body(candidate, SMOKE)
        row["completion"] = (complete(candidate, SMOKE, body, timeout=12)
                             if budget.reserve(candidate, body, "smoke") else {"status": "budget_blocked"})
        results["candidates"].append(row)
        if row["completion"]["status"] in {"http_401", "http_402", "http_403", "http_429"}:
            break
    return results


def github_discovery(key):
    profile = api_request("github", "/user", key)
    result = {"origin": official_base("github"), "identity": status(profile)}
    if profile.failure:
        return result
    username = (profile.data or {}).get("login", "")
    result["identity"]["login"] = username if re.fullmatch(r"[a-zA-Z0-9-]{1,39}", username) else None
    repo_path = "/repos/" + REPOSITORY
    repository = api_request("github", repo_path, key)
    data = repository.data or {}
    result["repository"] = {**status(repository), "matches": data.get("full_name", "").lower() == REPOSITORY.lower(),
                            "main_is_default": data.get("default_branch") == "main",
                            "private": data.get("private"),
                            "repo_role": {k: v for k, v in (data.get("permissions") or {}).items() if type(v) is bool}}
    if not repository.failure and result["repository"]["matches"]:
        content = api_request("github", repo_path + "/contents/README.md?ref=main", key)
        result["contents_read"] = {**status(content), "file": (content.data or {}).get("type") == "file"}
    rate = api_request("github", "/rate_limit", key)
    core = (rate.data or {}).get("resources", {}).get("core", {})
    result["rate_limit"] = {**status(rate), **{k: core[k] for k in ("limit", "remaining", "used", "reset")
                                              if type(core.get(k)) is int}}
    result["write_test"] = "skipped_read_only"
    return result


_CF_ANALYTICS = """
query($accountTag: string!, $start: Time!, $end: Time!) {
  viewer { accounts(filter: {accountTag: $accountTag}) {
    requests: aiGatewayRequestsAdaptiveGroups(limit: 1,
      filter: {datetimeHour_geq: $start, datetimeHour_leq: $end}, orderBy: [datetimeMinute_ASC]) { count }
  } }
}
"""


def cloudflare_discovery(account_id, token):
    result = {"origin": official_base("cloudflare"), "inference": "skipped_read_only"}
    if not re.fullmatch("[a-fA-F0-9]{32}", account_id):
        return {**result, "token_verification": {"status": "missing_or_invalid_account_id"}}
    account = "/accounts/" + account_id
    verify_path = account + "/tokens/verify" if token.startswith("cfat_") else "/user/tokens/verify"
    verification = api_request("cloudflare", verify_path, token)
    token_result = (verification.data or {}).get("result") or {}
    result["token_verification"] = {**status(verification), "active": token_result.get("status") == "active"}
    if not result["token_verification"]["active"]:
        return result
    for label, path in (("account", account), ("workers_ai_catalogue", account + "/ai/models/search?per_page=5"),
                        ("gateways", account + "/ai-gateway/gateways?per_page=5")):
        reply = api_request("cloudflare", path, token)
        body = reply.data or {}
        rows = body.get("result")
        result[label] = {**status(reply), "api_success": body.get("success") is True}
        if isinstance(rows, list):
            result[label]["sample_rows"] = len(rows)
        if label == "gateways" and isinstance(rows, list):
            result[label]["settings"] = [{key: data[key] for key in (
                "collect_logs", "cache_ttl", "rate_limiting_interval", "rate_limiting_limit", "authentication")
                if type(data.get(key)) in {int, bool}} for data in rows if isinstance(data, dict)]
    end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(days=1)
    variables = {"accountTag": account_id, "start": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "end": end.strftime("%Y-%m-%dT%H:%M:%SZ")}
    analytics = api_request("cloudflare", "/graphql", token,
                            body={"query": _CF_ANALYTICS, "variables": variables})
    body = analytics.data or {}
    accounts = ((body.get("data") or {}).get("viewer") or {}).get("accounts") or []
    result["gateway_analytics"] = {**status(analytics), "graphql_errors": len(body.get("errors") or ()),
                                   "account_visible": bool(accounts),
                                   "sample_aggregate_rows": sum(len(item.get("requests") or ()) for item in accounts)}
    return result


def audit_history(keys):
    tokens = {name: value.encode() for name, value in keys.items() if len(value) >= 16}
    hits = set()
    tracked = subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
    objects = subprocess.check_output(["git", "rev-list", "--objects", "--all"]).splitlines()
    with subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for row in objects:
            proc.stdin.write(row.split(b" ", 1)[0] + b"\n")
            proc.stdin.flush()
            _, kind, size = proc.stdout.readline().split()
            value = proc.stdout.read(int(size))
            proc.stdout.read(1)
            if kind in {b"blob", b"commit", b"tag"}:
                hits.update(name for name, token in tokens.items() if token in value)
    staged = subprocess.check_output(["git", "diff", "--cached", "--name-only", "-z"])
    return {"history_objects_checked": len(objects), "history_matches": sorted(hits),
            "tracked_env_files": [name for name in tracked if Path(name).name.startswith(".env")
                                  and Path(name).name != ".env.example"],
            "staged_paths": len([name for name in staged.split(b"\0") if name])}


def validate(keys, budget):
    with ThreadPoolExecutor(max_workers=5, thread_name_prefix="yai-qa-api") as pool:
        tasks = {name: pool.submit(llm_discovery, name, budget) for name in ("groq", "openrouter", "tokenrouter")}
        tasks["github"] = pool.submit(github_discovery, keys["GITHUB_TOKEN"])
        tasks["cloudflare"] = pool.submit(cloudflare_discovery, keys["CLOUDFLARE_ACCOUNT_ID"], keys["CLOUDFLARE_API_TOKEN"])
        return {name: pending.result() for name, pending in tasks.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prompt-missing", action="store_true")
    parser.add_argument("--audit-history", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("Dùng đường dẫn kết quả mới.")
    keys = credentials(args.prompt_missing)
    budget = CompletionBudget(ROOT / "completion-budget.sqlite3")
    history = audit_history(keys) if args.audit_history else None
    checks = validate(keys, budget)
    report = {"providers": checks, "initial_budget": budget.snapshot(), "git_privacy": history,
              "synthetic_smoke": SMOKE}
    write_record(args.output, report)
    for name, row in checks.items():
        if "candidates" in row:
            print(name, row["auth"], row["catalogue_count"],
                  [(item["candidate"]["model"], item["completion"]["status"], item["completion"].get("latency_ms"))
                   for item in row["candidates"]])
        elif name == "github":
            print(name, row["identity"]["status"], row.get("repository", {}).get("status"))
        else:
            print(name, row["token_verification"]["status"], row.get("workers_ai_catalogue", {}).get("status"),
                  row.get("gateways", {}).get("status"))


if __name__ == "__main__":
    main()
