"""Configuration and defaults for the monitoring project."""
from __future__ import annotations
from dataclasses import dataclass
from typing import List


@dataclass
class Config:
    default_fashion_candidates: List[str] = (
        ["XLY", "LUXE", "RTH"]
    )
    default_vix: str = "^VIX"
    reports_dir: str = "reports"


cfg = Config()
