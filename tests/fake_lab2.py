"""Поддельные выводы ЛР2 (объекты, оповещения, эмбеддинги) той же формы — только для проверки lab4_05_lab2.

python tests/fake_lab2.py <папка> <путь к ATML_Laba2>   →   <папка>/results/*, <папка>/labkit.py
"""
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def make(out: Path, lab2: Path, n=600, seed=0):
    sys.path.insert(0, str(lab2))
    import labkit as lk
    rng = np.random.default_rng(seed)
    res = out / "results"
    res.mkdir(parents=True, exist_ok=True)
    shutil.copy(lab2 / "labkit.py", out / "labkit.py")
    n_alert = 50
    A = pd.DataFrame({"date": pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 500 * 24, n_alert), "h"),
                      "is_service": rng.integers(0, 2, n_alert), "is_severe": rng.integers(0, 2, n_alert)})
    A.to_parquet(res / "alerts_clean.parquet")
    np.save(res / "alert_emb.npy", rng.normal(size=(n_alert, 32)).astype("float32"))
    start = {"train": "2025-01-01", "val": "2026-04-01", "test": "2026-07-01", "holdout": "2026-09-01"}
    for p, t0 in start.items():
        o = pd.DataFrame({c: rng.normal(size=n) for c in lk.NUM_FEATURES + lk.TEXT_FEATURES})
        for i in range(lk.TOP_ALERTS):
            o[f"alert_{i}"] = np.where(rng.random(n) < 0.3, rng.integers(0, n_alert, n), -1)
            o[f"alert_lvl_{i}"] = rng.integers(0, 5, n)
        o["T"] = pd.Timestamp(t0) + pd.to_timedelta(rng.integers(0, 60 * 24, n), "h")
        o["station"] = rng.integers(0, 50, n).astype(str)
        o["y_drop"] = (o[lk.NUM_FEATURES[0]] + rng.normal(0, 1, n) > 1.2).astype(int)
        o["weight"] = 1.0
        o.to_parquet(res / f"objects_{p}.parquet")
        np.save(res / f"img_emb_{p}.npy", rng.normal(size=(n, 64)).astype("float32"))
    return res


if __name__ == "__main__":
    print("→", make(Path(sys.argv[1]), Path(sys.argv[2])))
