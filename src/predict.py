import argparse, json, joblib, numpy as np
from pathlib import Path

def load_artifacts(model_dir):
    model = joblib.load(model_dir/"model.pkl")
    scaler = joblib.load(model_dir/"scaler.pkl")
    feat = json.loads((model_dir/"feature_names.json").read_text())
    return model, scaler, feat

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="models")
    ap.add_argument("--run_id", required=True)
    args = ap.parse_args()

    model_dir = Path(args.model_dir)/args.run_id
    model, scaler, feat = load_artifacts(model_dir)

    # demo batch of two rows
    X = np.array([[5.1,3.5,1.4,0.2],[6.3,3.0,5.9,2.1]])
    Xs = scaler.transform(X)
    pred = model.predict(Xs)
    print("Pred:", pred.tolist())
