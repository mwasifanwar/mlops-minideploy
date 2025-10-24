import json, os, random, numpy as np
from pathlib import Path

def seed_all(seed=42):
    random.seed(seed); np.random.seed(seed)

def ensure_dir(p): Path(p).mkdir(parents=True, exist_ok=True)

def save_json(path, obj):
    ensure_dir(Path(path).parent); Path(path).write_text(json.dumps(obj, indent=2))

def read_json(path):
    return json.loads(Path(path).read_text())
