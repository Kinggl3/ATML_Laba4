# %% [markdown]
# # ЛР4 · lab4_05 — перенос оптимизатора в модель из ЛР2 (M4 gated fusion)
#
# Задание 4, первая часть: «использовать выбранный оптимизатор в модели из лабораторной 1 или 2».
# **Accelerator:** GPU T4 ×1. **Internet:** да (клонируется код ЛР2). Время: ~40–60 мин.
# **Inputs:** выводы ноутбуков ЛР2 `lab-00-data` и `lab-01-embed` (объекты, эмбеддинги оповещений и изображений),
# вывод `lab4-00-data` и `lab4-02-main`.
#
# Модель и обучение — из ЛР2 без изменений (`lab_03_neural.py`: M4, до 12 эпох, батч 1024, обрезка градиента 1,0,
# ранняя остановка по PR-AUC на val). Меняется только оптимизатор. Скорость обучения для новой модели подбирается
# той же процедурой, что в lab4_01, но по трём значениям вокруг середины сетки (seed 0), критерий — PR-AUC на val.
# Затем 5 seed на вариант; PR-AUC на test ЛР2 — только отчётная цифра.
# **Output:** `lab2_runs.csv`, `lab2_summary.csv`, `lab2_tune.csv`.

# %%
import os, sys, json, time, subprocess, copy
from pathlib import Path


def _find(name):
    for root in ["/kaggle/input", "/kaggle/working", "."]:
        for dp, dn, fn in os.walk(root, followlinks=True):
            if name in fn:
                return dp
    raise FileNotFoundError(f"{name}: подключите нужный вывод как Input")


sys.path.insert(0, _find("optlab.py"))
import numpy as np, pandas as pd, torch
import optlab as ol, optstat as st
OUT = ol.results_dir()
LAB2_URL, LAB2_COMMIT = "https://github.com/Kinggl3/ATML_Laba2", "cd50432f076ff0bf1421511b7a1a0aa85d87eb0e"
LAB2 = os.environ.get("LAB2_DIR", "/kaggle/working/ATML_Laba2")
if not os.path.exists(f"{LAB2}/notebooks/src/lab_03_neural.py"):
    subprocess.run(["git", "clone", LAB2_URL, LAB2], check=True)
    subprocess.run(["git", "-C", LAB2, "checkout", "-q", LAB2_COMMIT], check=True)
sel = json.loads(Path(_find("selection.json"), "selection.json").read_text(encoding="utf-8"))
S, C = sel["selected"], sel["contrast"] or ("momentum" if ol.FAMILY[sel["selected"]] == "adaptive" else "adamw")
print("выбранный:", S, "| контраст:", C)

# %% [markdown]
# ## Данные, тензоры и модели — код ЛР2 как есть

# %%
src = (Path(LAB2) / "notebooks/src/lab_03_neural.py").read_text(encoding="utf-8")
cells = [c for c in ("\n" + src).split("\n# %%") if c.strip() and not c.startswith(" [markdown]")]


def cell_with(text):
    hit = [c for c in cells if text in c]
    assert len(hit) == 1, f"в коде ЛР2 не найдена ячейка с «{text}»"
    return hit[0]


G = {"__name__": "lab2"}
for c in (cell_with("import labkit as lk"),          # загрузка данных
          cell_with("TS = {p: tensors("),            # тензоры модальностей
          cell_with("def make(kind"),                # модели M4 / M5
          cell_with("def batches(").split("\ndef train(")[0]):   # batches, predict (train — ниже, с параметром)
    exec(compile(c, "lab_03_neural.py", "exec"), G)
lk, O, TS, make, batches, predict, F, nn, dev = (G[k] for k in ("lk", "O", "TS", "make", "batches", "predict", "F", "nn", "dev"))
MAX_EPOCHS = G["MAX_EPOCHS"]
print({p: len(TS[p]["y"]) for p in TS}, "| устройство:", dev)

# %%
def train(opt, lr, seed, kind="gated"):
    """Обучение из ЛР2 (функция train), оптимизатор — параметр."""
    torch.manual_seed(seed); np.random.seed(seed)
    model = make(kind)
    optim = ol.make_optimizer(opt, model.parameters(), lr, 1e-4)
    best, best_state, best_ep, bad, nonfinite = -1, None, 0, 0, 0
    t0 = time.time()
    for ep in range(MAX_EPOCHS):
        model.train()
        for b in batches(TS["train"], 1024, True, seed + ep):
            loss = (F.binary_cross_entropy_with_logits(model(b), b["y"], reduction="none") * b["w"]).sum() / b["w"].sum()
            if not torch.isfinite(loss):
                nonfinite += 1
                continue
            optim.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); optim.step()
        pr = lk.metrics(O["val"]["y_drop"], np.nan_to_num(predict(model, TS["val"])))["pr_auc"]
        if pr > best:
            best, best_state, best_ep, bad = pr, copy.deepcopy(model.state_dict()), ep + 1, 0
        else:
            bad += 1
            if bad >= 3:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    te = lk.metrics(O["test"]["y_drop"], np.nan_to_num(predict(model, TS["test"])))
    return {"opt": opt, "lr": lr, "seed": seed, "best_epoch": best_ep, "val_pr_auc": best, "test_pr_auc": te["pr_auc"],
            "test_auroc": te["auroc"], "test_brier": te["brier"], "fit_sec": round(time.time() - t0, 1),
            "nonfinite_steps": nonfinite, "unstable": bool(nonfinite > 0 or best_state is None)}

# %% [markdown]
# ## Подбор скорости обучения для модели ЛР2

# %%
rows = []
for o in dict.fromkeys([S, C]):
    for lr in ol.LR_GRID[o][1:4]:
        rows.append({**train(o, lr, ol.SEED_TUNE), "stage": "tune"})
        print(rows[-1])
tune = pd.DataFrame(rows)
tune.to_csv(OUT / "lab2_tune.csv", index=False)
lr2 = {o: float(g.loc[g["val_pr_auc"].idxmax(), "lr"]) for o, g in tune.groupby("opt")}
print("выбрано:", lr2)

# %% [markdown]
# ## 5 seed: настройка ЛР2 (AdamW, lr 1e-3), выбранный оптимизатор, контраст

# %%
variants = {"lab2_adamw": ("adamw", 1e-3), f"sel_{S}": (S, lr2[S]), f"contrast_{C}": (C, lr2[C])}
rows = []
for name, (o, lr) in variants.items():
    for s in ol.seeds():
        rows.append({"variant": name, **train(o, lr, s)})
        print(rows[-1])
runs = pd.DataFrame(rows)
runs.to_csv(OUT / "lab2_runs.csv", index=False)
out = []
ref = runs[runs["variant"] == "lab2_adamw"].sort_values("seed")
for name, g in runs.groupby("variant", sort=False):
    g = g.sort_values("seed")
    vm, vci = st.ci_t(g["val_pr_auc"]); tm, tci = st.ci_t(g["test_pr_auc"])
    dm, dci = st.ci_t(g["test_pr_auc"].to_numpy() - ref["test_pr_auc"].to_numpy())
    out.append({"вариант": name, "оптимизатор": ol.TITLE[g["opt"].iloc[0]], "lr": g["lr"].iloc[0], "PR-AUC val": vm, "± val": vci,
                "PR-AUC test": tm, "± test": tci, "Δ test к настройке ЛР2": dm, "± Δ": dci,
                "эпох": g["best_epoch"].mean(), "время, с": g["fit_sec"].mean(), "нестабильных": int(g["unstable"].sum())})
summ = pd.DataFrame(out)
summ.to_csv(OUT / "lab2_summary.csv", index=False)
print(st.md_table(summ, fmt={"lr": "g", "эпох": ".1f", "время, с": ".0f"}))
