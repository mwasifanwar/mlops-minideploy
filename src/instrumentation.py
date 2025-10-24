import time, json
from loguru import logger
from prometheus_client import Counter, Histogram

PRED_COUNT = Counter("pred_total", "Total predictions")
PRED_LAT  = Histogram("pred_latency_seconds", "Prediction latency")

def setup_logging():
    logger.remove()
    logger.add(lambda msg: print(msg, end=""), serialize=True)

class timed:
    def __enter__(self): self.t = time.time()
    def __exit__(self, exc_type, exc, tb): self.elapsed = time.time()-self.t
