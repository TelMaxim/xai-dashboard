"""
Pytest configuration — adds backend/ and backend/scripts/ to sys.path so that
tests can import from `app.*` and from `benchmark` without extra setup.
"""
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parents[1]
_SCRIPTS = _BACKEND / "scripts"

for p in (_BACKEND, _SCRIPTS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
