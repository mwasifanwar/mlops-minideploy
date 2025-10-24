from pathlib import Path
import json, joblib, subprocess, sys

def test_training_writes_artifacts(tmp_path):
    # run training
    out = subprocess.run([sys.executable, "-m", "src.train", "--config", "config.yaml"], check=True, capture_output=True)
    # check latest dir has files
    m = Path("models")
    runs = [p for p in m.iterdir() if p.is_dir()]
    assert runs, "no artifact dirs"
    latest = max(runs, key=lambda p: p.stat().st_mtime)
    assert (latest/"model.pkl").exists()
    assert (latest/"scaler.pkl").exists()
    assert (latest/"feature_names.json").exists()
    mets = json.loads((latest/"metrics.json").read_text())
    assert 0 <= mets["accuracy"] <= 1
