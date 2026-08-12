"""Where things live. Paths only.

Tests monkey-patch these attributes, so every consumer must read them at call
time (``config.STORE``), never bind them at import time.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STORE = ROOT / "store"
KNOWLEDGE = ROOT / "lab" / "knowledge"
