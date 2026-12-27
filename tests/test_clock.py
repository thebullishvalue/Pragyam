"""No date from the machine's own clock: the hosted server keeps UTC, a computer in India IST."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAIVE = re.compile(r"\b(?:date|datetime|Timestamp)\.today\(\)|\b(?:datetime|Timestamp)\.now\(\)|\butcnow\(\)")
APART = {".claude", "tests", "studies", "research", "venv", ".venv"}      # not the app
LOGGERS = {"logger_config.py"}                                             # the log's own times of day


def test_nothing_takes_the_date_from_the_machines_clock():
    seen = [f for f in ROOT.rglob("*.py") if not APART & set(f.relative_to(ROOT).parts) and f.name not in LOGGERS]
    assert len(seen) > 10
    assert [f"{f.relative_to(ROOT)}: {m}" for f in seen for m in NAIVE.findall(f.read_text(encoding="utf-8"))] == []
