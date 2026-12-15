"""Đo thử lời dẫn Groq sau khi backend đã chốt kế hoạch phản hồi."""

import argparse
import json
from pathlib import Path
from time import sleep

from nlp import fold_text
from response_plan import plan_response, render_response
from scripts.evaluate_phase5_3_1 import timing
from scripts.evaluate_phase5_3_3 import MODEL
from scripts.live_qa import credentials, write_record
from semantic_cloud import Candidate, GROQ_MODELS, complete
from turn_semantics import AFFECT_LABELS


def decode(content, _text):
    item = json.loads(content)
    if type(item) is not dict or set(item) != {"opening"} or type(item["opening"]) is not str or len(item["opening"]) > 200:
        raise ValueError("invalid_opening")
    return item


def checklist(reply, row):
    """A small content-and-style rubric. It does not infer clinical correctness."""
    text = fold_text(reply)
    return {"concepts": all(any(fold_text(option) in text for option in options)
                            for options in row["spec"].get("reply_has", ())),
            "one_question": reply.count("?") <= 1,
            "no_redundant_time_phrase": "trong khoang tu " not in text,
            "no_generic_reprompt": "minh chua hieu ro y ban" not in text}


def compare(before, after, output):
    if not credentials(False, ("GROQ_API_KEY",))["GROQ_API_KEY"]:
        raise ValueError("Thiếu cấu hình Groq cho thử nghiệm lời dẫn.")
    ids = {"D02", "F02"}
    prior = {row["id"]: row for row in json.loads(before.read_text("utf-8"))["rows"] if row["id"] in ids}
    newer = [row for row in json.loads(after.read_text("utf-8"))["rows"] if row["id"] in ids]
    assert set(prior) == {row["id"] for row in newer} == ids
    prices = GROQ_MODELS[MODEL]
    candidate = Candidate("groq", MODEL, prices[0], prices[1], structured=True, reasoning=prices[2])
    rows = []
    for row in newer:
        if rows:
            sleep(17)
        received = row["received"]
        verified = received["processing"]["turn_semantics"]
        reply = received["reply"]
        kinds = [item["kind"] for item in verified["affect"]]
        existing = received["processing"].get("wording_plan", {}).get("opening") or reply.split(". ", 1)[0] + "."
        body = reply.removeprefix(existing + " ")
        assert body != reply and kinds
        plan = plan_response(body, existing, kinds, physical=True)
        context = {"verified_emotions": [AFFECT_LABELS[kind] for kind in kinds], "recorded_signs": row["observed"],
                   "next_question": (received["pending_question"] or {}).get("text"),
                   "protected_response": body}
        request = {"model": MODEL, "temperature": 0, "max_completion_tokens": 192, "reasoning_effort": prices[2],
                   "include_reasoning": False, "response_format": {"type": "json_schema", "json_schema": {
                       "name": "yai_opening_research", "strict": True, "schema": {
                           "type": "object", "required": ["opening"], "additionalProperties": False,
                           "properties": {"opening": {"type": "string"}}}}},
                   "messages": [{"role": "system", "content": "Viết một câu mở đầu tiếng Việt tự nhiên nối với kế hoạch. "
                                "Chỉ phản ánh cảm xúc được nêu, giữ ý và ngôi xưng mình/bạn. "
                                "Không thêm dữ kiện, lời khuyên hoặc câu hỏi. Chỉ trả opening."},
                                {"role": "user", "content": json.dumps(context, ensure_ascii=False)}]}
        call = complete(candidate, row["spec"]["text"], request, timeout=4, decoder=decode)
        proposed = (call["proposal"] or {}).get("opening")
        rendered, accepted = render_response(plan, proposed)
        rows.append({"id": row["id"], "baseline": prior[row["id"]]["received"]["reply"], "runtime": reply,
                     "research": rendered, "accepted": accepted, "clinical_body_preserved": rendered.endswith(body),
                     "criteria": {"baseline": checklist(prior[row["id"]]["received"]["reply"], row),
                                  "runtime": checklist(reply, row), "research": checklist(rendered, row)},
                     "call": call})
    result = {"rows": rows, "additional_latency": timing([row["call"]["latency_ms"] for row in rows]),
              "accepted": sum(row["accepted"] for row in rows)}
    write_record(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.before, args.after, args.output)
    print(json.dumps({"accepted": result["accepted"], "additional_latency": result["additional_latency"]}, ensure_ascii=False))
