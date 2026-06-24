from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path


def make_run_id(video_path: Path, *, now: datetime | None = None) -> str:
    timestamp = (now or datetime.now()).strftime("%Y%m%d_%H%M%S")
    stem = slugify(video_path.stem)
    return f"{timestamp}_{stem}" if stem else timestamp


def slugify(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-._")
    return slug[:80]
