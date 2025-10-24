import subprocess, sys, time, httpx, os

def _ensure_trained():
    subprocess.run([sys.executable, "-m", "src.train", "--config", "config.yaml"], check=True)

def test_predict_endpoint():
    _ensure_trained()
    # start server
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--port", "8011"])
    time.sleep(2)
    try:
        r = httpx.post("http://127.0.0.1:8011/predict", json={
            "sepal_length":5.1,"sepal_width":3.5,"petal_length":1.4,"petal_width":0.2
        }, timeout=10)
        assert r.status_code == 200
        assert "prediction" in r.json()
    finally:
        proc.terminate()
