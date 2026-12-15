"""Đánh giá Semantic NLU trên cùng bộ 21 lượt tổng hợp qua API thật."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import sleep
import re

from cloud_api import api_request
from scripts.benchmark_phase5_2 import _estimated_cost, _groq_wait, score, summarize
from scripts.live_qa import credentials, write_record
from semantic_cloud import Candidate, DEEPSEEK, GROQ_MODELS, complete, decode_turn, token_for, turn_body


FIXTURE = Path("data/phase5_3_semantic.jsonl")
FIXTURE_SHA256 = "3a71901cc7b8c5c60332e49f693c2873cc90c2190bc6c4c6b5fd910c4c8491a6"
KEYS = ("GROQ_API_KEY", "OPENROUTER_API_KEY", "TOKENROUTER_API_KEY", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN")


def status(reply):
    return {"http_status": reply.status, "status": reply.failure or "ok", "latency_ms": round(reply.latency_ms, 2),
            "limits": reply.limits or {}}


def measure(name, cases):
    key = token_for(name)
    response = api_request(name, "/models", key, max_bytes=2500000)
    rows = response.data.get("data", []) if isinstance(response.data, dict) else []
    models = {row["id"]: row for row in rows if isinstance(row, dict) and "id" in row}
    report = {"catalogue": {**status(response), "model_count": len(models)}}
    if name == "groq":
        mid = "openai/gpt-oss-20b"
        ip, op, effort = GROQ_MODELS[mid]
        model = Candidate(name, mid, ip, op, True, effort)
    elif name == "tokenrouter":
        model = Candidate(name, DEEPSEEK, 0, 0, False)
    else:
        free = [row for m, row in models.items() if m.endswith(":free") and all(
            str(row.get("pricing", {}).get(part)) in {"0", "0.0", "0.00"} for part in ("prompt", "completion"))]
        report["key"] = status(api_request(name, "/key", key))
        preferred = ("google/gemma-4-26b-a4b-it:free", "meta/muse-ember-1.1:free")
        report["free_model_count"] = len(free)
        by_id = {row["id"]: row for row in free}
        model_row = next((by_id[mid] for mid in preferred if mid in by_id), None)
        if not model_row:
            return {**report, "status": "verified_free_model_unavailable"}
        params = model_row.get("supported_parameters") or []
        model = Candidate(name, model_row["id"], 0, 0, "structured_outputs" in params,
                          "none" if "reasoning" in params else None, "response_format" in params)
    report["model"] = model.model
    if not key or model.model not in models:
        return {**report, "status": "missing_key_or_model_unavailable"}
    observations = []
    last = None
    for case in cases:
        body = turn_body(model, case["text"], known=case.get("known", ()), pending=case.get("hint"))
        if last and name == "groq":
            sleep(6.25)
            _groq_wait(last, body)
        result = complete(model, case["text"], body, timeout=4, decoder=decode_turn)
        result["estimated_usd"] = _estimated_cost(result["usage"], model)
        last = result
        observation = {"id": case["id"], "group": case["group"], **result}
        if result["proposal"] is not None:
            observation["checks"] = score(case, result["proposal"])
        observations.append(observation)
        if result["http_status"] in {401, 403, 404, 429}:
            observations.extend({"id": case["id"], "attempted": False, "status": "provider_blocked"}
                                for case in cases[len(observations):])
            break
    return {**report, "measurements": summarize(observations), "records": observations}


def workers_ai(keys):
    account, token = (keys[name] for name in KEYS[-2:])
    if not token or not re.fullmatch(r"[0-9a-f]{32}", account):
        return {"status": "missing_credential"}
    auth = api_request("cloudflare", "/user/tokens/verify", token)
    prefix = f"/accounts/{account}/ai"
    listing = api_request("cloudflare", prefix + "/models/search", token)
    models = listing.data.get("result", []) if isinstance(listing.data, dict) else []
    names = {row.get("name") for row in models if isinstance(row, dict)}
    model = next((name for name in ("@cf/meta/llama-3.1-8b-instruct-fast", "@cf/meta/llama-3.1-8b-instruct")
                  if name in names), "@cf/meta/llama-3.1-8b-instruct")
    report = {"auth": status(auth), "catalogue": {**status(listing), "count": len(models), "model_listed": model in names},
              "model": model}
    text = "Tui ho khan, không sốt."
    request = turn_body(Candidate("groq", "openai/gpt-oss-20b", 0, 0, False), text)
    result = api_request("cloudflare", prefix + "/run/" + model, token, timeout=6,
                         body={"messages": request["messages"], "max_tokens": 192, "temperature": 0})
    report["inference"] = status(result)
    if not result.failure:
        try:
            report["proposal"] = decode_turn(result.data["result"]["response"], text)
            report["json_valid"] = True
        except (TypeError, KeyError, ValueError):
            report["json_valid"] = False
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompt-missing", action="store_true")
    parser.add_argument("--providers", nargs="+", choices=("groq", "openrouter", "tokenrouter", "cloudflare"),
                        default=("groq", "openrouter", "tokenrouter", "cloudflare"))
    args = parser.parse_args()
    bits = FIXTURE.read_bytes()
    if sha256(bits).hexdigest() != FIXTURE_SHA256:
        raise ValueError("SHA-256 của bộ benchmark đã thay đổi")
    cases = [json.loads(line) for line in bits.splitlines()]
    if len(cases) != 21 or len({row["id"] for row in cases}) != 21 or len({row["group"] for row in cases}) != 7:
        raise ValueError("Tập benchmark thiếu tình huống hoặc trùng ID")
    required = [provider.upper() + "_API_KEY" for provider in set(args.providers) - {"cloudflare"}]
    if "cloudflare" in args.providers:
        required.extend(KEYS[-2:])
    keys = credentials(args.prompt_missing, required)
    args.output.mkdir(parents=True, exist_ok=False)
    write_record(args.output / "manifest.json", {"sha256": sha256(bits).hexdigest(), "count": len(cases)})
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {provider: pool.submit(measure, provider, cases) for provider in set(args.providers) - {"cloudflare"}}
        if "cloudflare" in args.providers:
            jobs["cloudflare"] = pool.submit(workers_ai, keys)
        for name in ("cloudflare", "openrouter", "tokenrouter", "groq"):
            if name not in jobs:
                continue
            report = jobs[name].result()
            write_record(args.output / (name + ".json"), report)
            print(name, {key: report[key] for key in ("model", "inference", "status", "measurements") if key in report}, flush=True)


if __name__ == "__main__":
    main()
