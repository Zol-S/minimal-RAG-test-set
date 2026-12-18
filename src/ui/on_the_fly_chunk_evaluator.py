"""Loader for the on-the-fly chunk evaluator (parts joined at import time)."""
from pathlib import Path
_parts_dir = Path(__file__).resolve().parent / "_otf_parts"
_code = "".join(
    p.read_text(encoding="utf-8")
    for p in sorted(_parts_dir.glob("part*.txt"))
)
exec(compile(_code, str(Path(__file__).resolve()), "exec"), globals())
