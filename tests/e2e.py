"""Сквозной прогон ноутбуков ЛР4 на синтетике (малый бюджет, 3 seed, CPU); lab4_05 — tests/fake_lab2.py.

python tests/e2e.py /tmp/e2e /путь/к/vkr-transit [--only lab4_06_summary]
Проверяет только, что код работает от начала до конца; цифры синтетики смысла не имеют.
"""
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
WORK = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/e2e").resolve()
VKR = Path(sys.argv[2] if len(sys.argv) > 2 else REPO.parent / "vkr-transit").resolve()
ONLY = sys.argv[sys.argv.index("--only") + 1:] if "--only" in sys.argv else None
if not ONLY:
    shutil.rmtree(WORK, ignore_errors=True)
WORK.mkdir(parents=True, exist_ok=True)
for m in ["optlab.py", "optstoch.py", "optstat.py"]:
    shutil.copy(REPO / m, WORK / m)
os.chdir(WORK)
sys.path.insert(0, str(WORK))
sys.path.insert(0, str(REPO / "tests"))
sys.path.insert(0, str(REPO / "notebooks" / "src"))
os.environ.update({"LAB4_OUT": str(WORK), "VKR_DIR": str(VKR), "VKR_LAB": str(WORK / "synth" / "lab"),
                   "LAB4_STEPS": "60", "LAB4_STEPS_TUNE": "30", "LAB4_EVAL_EVERY": "20", "LAB4_CHANNELS": "8",
                   "LAB4_SEEDS": "1,2,3", "LAB4_SEEDS_T": "42,1,2", "LAB4_EPOCHS_VKR": "3", "LAB4_PER_EPOCH_VKR": "160",
                   "LAB4_NOISE_K": "16", "LAB4_PATHS": "1", "LAB4_TARGET": "0.139", "LAB4_VKR16": str(WORK / "vkr16"),
                   "PYTHONWARNINGS": "ignore", "MPLBACKEND": "Agg"})
import warnings
warnings.filterwarnings("ignore")
import make_synthetic as ms
import build_notebooks as bn

if not (WORK / "synth" / "lab" / "ridership_wide.parquet").exists():
    ms.make(WORK / "synth")
    # прогнозы базовых моделей ВКР в формате ноутбука 16 (шумный факт) — для шага с гибридом
    sys.path.insert(0, str(VKR / "src"))
    import forecasting as fc
    d = fc.Data(WORK / "synth" / "lab")
    rng = np.random.default_rng(3)
    out = WORK / "vkr16" / "results" / "preds"
    out.mkdir(parents=True)
    for name, noise in (("lgbm_final", 0.10), ("chronos2", 0.13), ("gnn_od_in", 0.12)):
        for split, stride in (("stack", 2), ("val", 1)):
            o = d.origins(split, stride)
            y, _ = d.targets(o)
            np.savez_compressed(out / f"{name}__{split}.npz", origins=d.index[o].values.astype("datetime64[ns]"),
                                stations=d.stations, yhat=(y * rng.lognormal(0, noise, y.shape)).astype("float32"))

for nb in ["lab4_00_data", "lab4_01_tune", "lab4_02_main", "lab4_03_stoch", "lab4_03b_noise", "lab4_04_transfer", "lab4_06_summary"]:
    if ONLY and nb not in ONLY:
        continue
    t = time.time()
    print(f"\n{'=' * 30} {nb} {'=' * 30}", flush=True)
    code = bn.source(nb).replace("%%writefile", "# %%writefile") if nb != "lab4_00_data" else (bn.SRC / f"{nb}.py").read_text(encoding="utf-8")
    exec(compile(code, f"{nb}.py", "exec"), {"__name__": "__main__"})
    print(f"--- {nb}: {(time.time() - t) / 60:.1f} мин", flush=True)
print("\nСквозной прогон завершён:", WORK)
