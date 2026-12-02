import os, sys, json, time, glob, shutil
from pathlib import Path


def _find(name):
    for root in ["/kaggle/input", "/kaggle/working", "."]:
        for dp, dn, fn in os.walk(root, followlinks=True):
            if name in fn:
                return dp
    raise FileNotFoundError(f"{name}: подключите вывод ноутбука lab4-00-data (Add Input → Your Work → Notebooks)")


sys.path.insert(0, _find("optlab.py"))
import numpy as np, pandas as pd
import optlab as ol, optstat as st
OUT = ol.results_dir()
os.environ.setdefault("VKR_RESULTS", str(OUT / "vkr"))       # куда код ВКР пишет прогнозы (до импорта его модулей)
ol.clone_vkr(os.environ.get("VKR_DIR", "/kaggle/working/vkr-transit"))
print("код ВКР:", os.environ["VKR_SRC"], "| данные:", ol.find_lab())
pd.set_option("display.width", 220, "display.max_columns", 40)
