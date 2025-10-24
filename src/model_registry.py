from pathlib import Path

def latest_run_dir(base="models"):
    basep = Path(base)
    runs = sorted([p for p in basep.iterdir() if p.is_dir()], key=lambda p: p.stat().st_mtime, reverse=True)
    return runs[0] if runs else None
