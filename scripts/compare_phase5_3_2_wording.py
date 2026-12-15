"""Measure the additional Groq call for wording an already-grounded synthetic response."""

import argparse
import json
from pathlib import Path
from time import sleep

from scripts.evaluate_phase5_3_1 import timing
from scripts.live_qa import credentials, write_record
from semantic_cloud import Candidate, GROQ_MODELS, REPLY_STYLES, complete
from turn_semantics import acknowledge_affect


def decode_style(content, _text):
    result = json.loads(content)
    if type(result) is not dict or set(result) != {"style"} or type(result["style"]) is not str or result["style"] not in REPLY_STYLES:
        raise ValueError("invalid_style")
    return result


def compare(report, output):
    if not credentials(False, ("GROQ_API_KEY",))["GROQ_API_KEY"]:
        raise ValueError("Thiếu GROQ_API_KEY")
    old = json.loads(report.read_text("utf-8"))
    chosen = [r for r in old["rows"] if r["id"] in {"D01", "V05"} and r["index"] == 1]
    if len(chosen) != 2:
        raise ValueError("Cần hai lượt tổng hợp có cả triệu chứng và cảm xúc")
    model = "openai/gpt-oss-20b"
    input_price, output_price, effort = GROQ_MODELS[model]
    candidate = Candidate("groq", model, input_price, output_price, structured=True, reasoning=effort)
    evidence = []
    for row in chosen:
        if evidence:
            sleep(15)
        answer = row["received"]
        processing = answer["processing"]
        semantics = processing["turn_semantics"]
        question = answer["pending_question"] or {}
        plan = {"verified_facts": row["observed"], "uncertainties": [i["evidence"] for i in semantics["unmapped"]],
                "affect": [i["kind"] for i in semantics["affect"]],
                "assessment": [r.get("disease") for r in answer["results"]],
                "allowed_knowledge_response": answer["reply"], "next_question": question.get("text"),
                "constraints": "Giữ nội dung y tế và câu hỏi. Không thêm chẩn đoán, thuốc hoặc dữ kiện."}
        body = {"model": model, "temperature": 0, "max_completion_tokens": 192, "reasoning_effort": effort,
                "include_reasoning": False,
                "messages": [{"role": "system", "content": "Chọn lời dẫn tiếng Việt cho kế hoạch đã xác minh. "
                              "reflect nối cảm xúc với triệu chứng hiện có, brief ghi nhận ngắn, none để nguyên. Chỉ trả style."},
                             {"role": "user", "content": json.dumps(plan, ensure_ascii=False)}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "yai_style", "strict": True,
                                    "schema": {"type": "object", "required": ["style"], "additionalProperties": False,
                                               "properties": {"style": {"type": "string", "enum": sorted(REPLY_STYLES)}}}}}}
        call = complete(candidate, row["spec"]["text"], body, timeout=3, decoder=decode_style)
        style = (call.get("proposal") or {}).get("style")
        physical = [k for k, v in row["observed"].items() if v == "present"]
        original_style = processing.get("wording_plan", {}).get("style")
        original_lead, _ = acknowledge_affect({"turn_count": 1}, semantics["affect"], physical, style=original_style)
        body_text = answer["reply"].removeprefix(original_lead + " ")
        lead, accepted = acknowledge_affect({"turn_count": 1}, semantics["affect"], physical, style=style)
        revised = lead + " " + body_text if accepted else answer["reply"]
        preserved = revised.removeprefix((lead if accepted else original_lead) + " ") == body_text
        evidence.append({"id": row["id"], "initial_ms": row["ms"],
                         "initial_style": original_style, "second_call": call,
                         "possible_lead": lead if accepted else None, "unchanged_medical_segments": preserved})
    result = {"rows": evidence, "additional_latency": timing([row["second_call"]["latency_ms"] for row in evidence]),
              "extra_tokens": {name: sum(row["second_call"]["usage"].get(name, 0) for row in evidence)
                               for name in ("prompt_tokens", "completion_tokens")},
              "scope": "Post-processing style only. Medical payload was held constant; no diagnosis scoring benefit is possible."}
    write_record(output, result)
    print(json.dumps({"additional_latency": result["additional_latency"], "extra_tokens": result["extra_tokens"]}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.live, args.output)
