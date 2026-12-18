"""Project paths, and putting ``src`` on ``sys.path`` so ``core`` and
``generate_qa_set`` import when the app is launched with ``streamlit run``."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[2]       # .../src
PROJECT_ROOT = Path(__file__).resolve().parents[3]   # .../

if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
