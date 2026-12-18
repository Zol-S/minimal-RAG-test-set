"""On-the-fly chunk evaluator (Streamlit page split into modules).

Entry point: ``src/ui/on_the_fly_chunk_evaluator.py``.

Modules:
    paths      project paths + ``sys.path`` bootstrap (imported first)
    constants  required columns, failure modes, metric catalog, stage CSS
    cli        command-line arguments
    helpers    CSV validation, sampling, per-question ranking, MoE stop rule
    charts     live latency / per-type charts and MoE cards
    post_run   post-run analysis tabs
    screens    screen_1 (setup), screen_2 (metrics + stop rule), screen_3 (live run)
"""

from ui.chunk_evaluator import paths as _paths  # noqa: F401  (must run first)
