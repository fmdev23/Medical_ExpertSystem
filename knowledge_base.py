"""Read the source links used by active rules and patient guidance."""
import json
from functools import lru_cache
from pathlib import Path

KB_DIR=Path(__file__).resolve().parent/"knowledge_base"
MEDQUAD_REFERENCES = KB_DIR.parent / "artifacts/extensions/medquad_references.json"
MEDQUAD_TOPICS = {
    "common_cold": ("Common Cold", "commoncold.html"),
    "influenza": ("Flu", "flu.html"),
    "bronchitis": ("Acute Bronchitis", "acutebronchitis.html"),
    "gerd": ("GERD", "gerd.html"),
}


def medquad_reference(topic):
    if topic not in MEDQUAD_TOPICS:
        return None
    expected = "https://medlineplus.gov/" + MEDQUAD_TOPICS[topic][1]
    try:
        references = json.loads(MEDQUAD_REFERENCES.read_text("utf-8"))
        return expected if references.get("topics", {}).get(topic, {}).get("url") == expected else None
    except (OSError, ValueError, AttributeError):
        return None


@lru_cache(maxsize=1)
def get_rule_sources():
    try:
        return json.loads((KB_DIR/"rule_sources.json").read_text("utf-8"))
    except (OSError,ValueError):
        return {}


def get_sources_for_rule(disease_code):
    return get_rule_sources().get(disease_code,[])


def get_knowledge_status():
    return {"sourced_rules":len(get_rule_sources()),"guidance_file":"patient_guidance.json",
            "clinical_validation":False}
