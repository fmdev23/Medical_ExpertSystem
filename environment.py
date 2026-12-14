"""The application's local configuration format, also used by QA runners."""

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent
INFRASTRUCTURE_KEYS = {"GITHUB_TOKEN", "GH_TOKEN", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN"}


def load_environment(path=None, *, excluded=()):
    path = Path(path) if path else ROOT / ".env"
    if not path.is_file():
        return
    for line in path.read_text("utf-8-sig").splitlines():
        if not line.strip() or line.lstrip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key not in excluded and key.replace("_", "").isalnum():
            os.environ.setdefault(key, value.strip().strip("\"'"))
