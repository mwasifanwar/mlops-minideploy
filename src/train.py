import argparse, json
from pathlib import Path
import joblib, numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from .utils import seed_all, ensure_dir, save_json
from .metrics import classification_metrics

def main(cfg_path: str):
    import yaml
    cfg = yaml.safe_load(Path(cfg_path).read_text())
    seed_all(cfg["experiment"]["seed"])

    data = load_iris(as_frame=True)
    X = data.data.values
    y = data.target.values
    feature_names = data.feature_names
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=cfg["experiment"]["test_size"], random_state=cfg["experiment"]["seed"], stratify=y
    )

    scaler = StandardScaler().fit(Xtr)
    Xtr_s, Xte_s = scaler.transform(Xtr), scaler.transform(Xte)

    clf = RandomForestClassifier(
        n_estimators=cfg["experiment"]["n_estimators"],
        max_depth=cfg["experiment"]["max_depth"],
        random_state=cfg["experiment"]["seed"]
    )
    clf.fit(Xtr_s, ytr)
    yhat = clf.predict(Xte_s)
    mets = classification_metrics(yte, yhat)

    run_id = f"rf_{cfg['experiment']['n_estimators']}x{cfg['experiment']['max_depth']}"
    out_dir = Path("models")/run_id
    ensure_dir(out_dir)

    joblib.dump(clf, out_dir/"model.pkl")
    joblib.dump(scaler, out_dir/"scaler.pkl")
    save_json(out_dir/"feature_names.json", feature_names)
    save_json(out_dir/"metrics.json", mets)
    (out_dir/"version.txt").write_text(run_id)

    print("Saved artifacts to", out_dir)
    print("Metrics:", mets)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    main(args.config)
