"""
ЛР4. Статистический протокол, сводные таблицы, правило выбора и рисунки.

Все сравнения — по одним и тем же запускам (optlab.collect). Доверительные интервалы:
  по seed          — среднее по 5 запускам ± t-интервал 95%;
  по seed и дням   — иерархический бутстреп: ресемплируются seed и блоки дней периода (блок 7 суток);
  ранги            — критерий Фридмана по seed (один seed = одинаковые инициализация и порядок данных у всех
                     методов), средние ранги и критическая разность Неменьи.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import optlab as ol

T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
Q_NEMENYI_05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}
# Сводный балл (зафиксирован в протоколе до запуска). Все критерии — «меньше лучше».
WEIGHTS = {"val_wape": 0.40, "val_wape_std": 0.20, "abs_bias": 0.15, "steps_to_target": 0.15, "time_min": 0.05, "gpu_mb": 0.05}
CRIT_TITLE = {"val_wape": "WAPE на val", "val_wape_std": "разброс по seed", "abs_bias": "модуль смещения",
              "steps_to_target": "шагов до цели", "time_min": "время", "gpu_mb": "память"}
MAX_UNSTABLE = 1


def ci_t(x):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    n = len(x)
    if n < 2:
        return (float(x.mean()) if n else np.nan), np.nan
    return float(x.mean()), float(T975.get(n, 1.96) * x.std(ddof=1) / np.sqrt(n))


def md_table(df: pd.DataFrame, fmt=None, index=False) -> str:
    """Таблица Markdown без внешних библиотек. fmt: {столбец: формат} или общий формат для чисел."""
    if index:
        d = df.reset_index()
        d = d.rename(columns={d.columns[0]: df.index.name or ""})
    else:
        d = df
    fmt = fmt or {}

    def cell(v, c):
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "—"
        if isinstance(v, (bool, np.bool_)):
            return "да" if v else "нет"
        if isinstance(v, (float, np.floating)):
            return format(v, fmt.get(c, ".4f") if isinstance(fmt, dict) else fmt)
        return str(v)

    lines = ["| " + " | ".join(str(c) for c in d.columns) + " |", "| " + " | ".join("---" for _ in d.columns) + " |"]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(cell(r[c], c) for c in d.columns) + " |")
    return "\n".join(lines)


def arrays(row) -> dict:
    """Суммы по дням и режимам одного запуска."""
    return dict(np.load(Path(row["dir"]) / f"{row['tag']}.npz"))


# ---------------------------------------------------------------------------
# Сводка по методам
# ---------------------------------------------------------------------------
def summarize(df: pd.DataFrame, by="opt", steps=None) -> pd.DataFrame:
    """Одна строка на метод: качество, скорость, ресурсы, устойчивость."""
    rows = []
    for key, g in df.groupby(by, sort=False):
        g = g[g["ok"].astype(bool)]
        n = len(g)
        vm, vci = ci_t(g["val_wape"])
        r = {by: key, "n": n, "lr": g["lr"].iloc[0], "val_wape": vm, "val_wape_ci": vci,
             "val_wape_std": float(g["val_wape"].std(ddof=1)) if n > 1 else np.nan,
             "val_wape_min": float(g["val_wape"].min()), "val_wape_max": float(g["val_wape"].max()),
             "val_wape_h1": float(g["val_wape_h1"].mean()), "val_wape_h13-24": float(g["val_wape_h13-24"].mean()),
             "abs_bias": float(g["val_bias"].abs().mean()), "bias": float(g["val_bias"].mean()),
             "best_es": float(g["best_es"].mean()), "train_eval_loss": float(g["train_eval_loss"].mean()),
             "gap_es_train": float((g["best_es"] - g["train_eval_loss"]).mean()),
             "final_val_wape": float(g["final_val_wape"].mean()),
             "time_min": float(g["time_train_s"].mean() / 60), "s_per_step": float(g["s_per_step"].mean()),
             "gpu_mb": float(g["gpu_mb"].mean()) if g["gpu_mb"].notna().any() else np.nan,
             "clipped_share": float(g["clipped_share"].mean()), "unstable": int(g["unstable"].sum()),
             "nonfinite_runs": int((g["nonfinite_steps"] > 0).sum())}
        if "test_wape" in g:
            tm, tci = ci_t(g["test_wape"])
            r.update(test_wape=tm, test_wape_ci=tci, gap_test_val=tm - vm)
        hit = g["steps_to_target"].notna()
        cap = steps or int(g["steps"].max())
        r["reached"] = int(hit.sum())
        r["steps_to_target"] = float(g["steps_to_target"].fillna(cap).mean())       # не достиг → весь бюджет
        rows.append(r)
    return pd.DataFrame(rows)


def block_index(n_days, block, n_boot, rng):
    """Бутстреп движущимися блоками: индексы дней (n_boot, n_days)."""
    block = max(1, min(block, n_days))
    k = int(np.ceil(n_days / block))
    starts = rng.integers(0, n_days - block + 1, size=(n_boot, k))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)
    return idx[:, :n_days]


def boot_diff(df_a, df_b, split="val", n_boot=2000, block=7, seed=0):
    """Разность среднего по seed WAPE (A − B) и 95% интервал: ресемплируются seed (парно, если совпадают) и блоки дней."""
    A = np.stack([arrays(r)[f"{split}_ae_day"] for _, r in df_a.iterrows()])
    B = np.stack([arrays(r)[f"{split}_ae_day"] for _, r in df_b.iterrows()])
    y = arrays(df_a.iloc[0])[f"{split}_y_day"]
    rng = np.random.default_rng(seed)
    di = block_index(len(y), block, n_boot, rng)
    paired = len(A) == len(B) and list(df_a["seed"]) == list(df_b["seed"])
    sa = rng.integers(0, len(A), size=(n_boot, len(A)))
    sb = sa if paired else rng.integers(0, len(B), size=(n_boot, len(B)))
    ys = y[di].sum(1)
    wa = np.array([A[sa[i]][:, di[i]].sum(1).mean() for i in range(n_boot)]) / ys
    wb = np.array([B[sb[i]][:, di[i]].sum(1).mean() for i in range(n_boot)]) / ys
    d = wa - wb
    point = A.sum(1).mean() / y.sum() - B.sum(1).mean() / y.sum()
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return {"diff": float(point), "lo": float(np.quantile(d, 0.025)), "hi": float(np.quantile(d, 0.975)), "p": float(min(1.0, p)),
            "paired_seeds": bool(paired)}


def holm(pvals):
    """Поправка Холма: скорректированные p-значения в исходном порядке."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, (len(p) - i) * p[j])
        adj[j] = min(1.0, run)
    return adj


def pairwise_vs(df, ref, by="opt", split="val", block=7, n_boot=2000):
    """Все методы против ref: разность WAPE, интервал, p с поправкой Холма."""
    rows = []
    gref = df[df[by] == ref].sort_values("seed")
    for key, g in df.groupby(by, sort=False):
        if key == ref:
            continue
        r = boot_diff(g.sort_values("seed"), gref, split, n_boot, block)
        rows.append({by: key, "ref": ref, **r, "rel_%": 100 * r["diff"] / float(gref[f"{split}_wape"].mean())})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p"])
        out["significant"] = (out["p_holm"] < 0.05) & ((out["lo"] > 0) | (out["hi"] < 0))
    return out


def ranks(df, metric="val_wape", by="opt"):
    """Ранги методов внутри каждого seed, критерий Фридмана и критическая разность Неменьи."""
    from scipy import stats
    pv = df.pivot_table(index="seed", columns=by, values=metric).dropna()
    rk = pv.rank(axis=1)
    k, n = pv.shape[1], pv.shape[0]
    res = {"mean_rank": rk.mean().sort_values(), "n_seeds": n, "k": k}
    if n >= 2 and k >= 3:
        st, p = stats.friedmanchisquare(*[pv[c].to_numpy() for c in pv.columns])
        res.update(friedman_chi2=float(st), friedman_p=float(p),
                   cd=float(Q_NEMENYI_05.get(k, 3.2) * np.sqrt(k * (k + 1) / (6.0 * n))))
    return res, rk


def score_table(summ: pd.DataFrame, by="opt") -> pd.DataFrame:
    """Сводный балл: каждый критерий приводится к [0, 1] (1 — лучший метод, 0 — худший), затем взвешенная сумма.
    Допуск: не более одного нестабильного запуска из пяти."""
    t = summ.set_index(by).copy()
    t["admitted"] = t["unstable"] <= MAX_UNSTABLE
    s = pd.Series(0.0, index=t.index)
    for c, w in WEIGHTS.items():
        x = t[c].astype(float)
        if x.isna().all() or x.max() - x.min() < 1e-12:          # критерий не различает методы — всем по 1
            part = pd.Series(1.0, index=t.index)
        else:
            part = (x.max() - x) / (x.max() - x.min())
        t[f"s_{c}"] = part.fillna(0.0)
        s += w * t[f"s_{c}"]
    t["score"] = s
    return t.reset_index().sort_values(["admitted", "score"], ascending=[False, False])


def pareto(summ, cols=("val_wape", "val_wape_std", "steps_to_target"), by="opt"):
    """Методы, которые не уступают другому сразу по всем критериям (меньше — лучше)."""
    X = summ[list(cols)].to_numpy(float)
    keep = []
    for i in range(len(X)):
        dom = any((X[j] <= X[i]).all() and (X[j] < X[i]).any() for j in range(len(X)) if j != i)
        keep.append(not dom)
    return list(summ[by][keep])


def select(df_main: pd.DataFrame, steps=None) -> dict:
    """Правило выбора из протокола (разд. 7)."""
    summ = summarize(df_main, steps=steps)
    sc = score_table(summ)
    adm = sc[sc["admitted"]]
    best = adm.iloc[0]["opt"] if len(adm) else sc.iloc[0]["opt"]
    other = adm[adm["opt"].map(ol.FAMILY) != ol.FAMILY[best]]
    contrast = other.iloc[0]["opt"] if len(other) else None
    by_wape = summ.sort_values("val_wape").iloc[0]["opt"]
    return {"selected": best, "contrast": contrast, "best_by_wape": by_wape, "pareto": pareto(summ),
            "lr": {r["opt"]: float(r["lr"]) for _, r in summ.iterrows()},
            "score": {r["opt"]: float(r["score"]) for _, r in sc.iterrows()},
            "admitted": {r["opt"]: bool(r["admitted"]) for _, r in sc.iterrows()}}


def variance_sources(df_src: pd.DataFrame, df_main: pd.DataFrame, opt: str, metric="val_wape") -> pd.DataFrame:
    """Разброс метрики, когда меняется только один источник случайности (базовый запуск — первый seed)."""
    base = df_main[(df_main["opt"] == opt)].sort_values("seed")
    b0 = base.iloc[0][metric]
    rows = []
    names = {"init": "инициализация весов", "data": "порядок и состав мини-батчей", "drop": "dropout",
             "rep": "повтор с теми же seed (GPU, AMP)"}
    for kind, nm in names.items():
        g = df_src[df_src["tag"].str.startswith(f"src__{kind}__")]
        x = np.r_[b0, g[metric].to_numpy(float)]
        rows.append({"источник": nm, "запусков": len(x), "среднее": float(x.mean()), "ст. откл.": float(x.std(ddof=1)) if len(x) > 1 else np.nan,
                     "размах": float(x.max() - x.min())})
    x = base[metric].to_numpy(float)
    rows.append({"источник": "всё вместе (5 seed основного сравнения)", "запусков": len(x), "среднее": float(x.mean()),
                 "ст. откл.": float(x.std(ddof=1)), "размах": float(x.max() - x.min())})
    out = pd.DataFrame(rows)
    tot = out["ст. откл."].iloc[-1] ** 2
    out["доля дисперсии, %"] = 100 * out["ст. откл."] ** 2 / tot if tot > 0 else np.nan
    return out


def regime_table(df: pd.DataFrame, split="val", by="opt") -> pd.DataFrame:
    """WAPE по режимам (типы дней, погода, события): строки — режимы, столбцы — методы, среднее по seed."""
    names = json.loads((Path(df.iloc[0]["dir"]) / f"{df.iloc[0]['tag']}.json").read_text(encoding="utf-8"))["slice_names"]
    acc = {}
    for _, r in df.iterrows():
        a = arrays(r)
        w = a[f"{split}_slice_ae"] / np.maximum(a[f"{split}_slice_y"], 1e-9)
        acc.setdefault(r[by], []).append(np.where(a[f"{split}_slice_y"] > 0, w, np.nan))
    t = pd.DataFrame({k: np.nanmean(np.stack(v), 0) for k, v in acc.items()}, index=names)
    a0 = arrays(df.iloc[0])
    t.insert(0, "доля потока, %", 100 * a0[f"{split}_slice_y"] / a0[f"{split}_y_day"].sum())
    return t


def rank_agreement(table: pd.DataFrame, overall: pd.Series) -> pd.DataFrame:
    """Согласие рейтинга методов в каждой строке таблицы с общим рейтингом: ρ Спирмена и лучший метод."""
    from scipy import stats
    rows = []
    cols = [c for c in table.columns if c in overall.index]
    for k, r in table[cols].iterrows():
        if r.isna().any():
            continue
        rho = stats.spearmanr(r.to_numpy(float), overall[cols].to_numpy(float))[0]
        rows.append({"режим": k, "лучший": r.astype(float).idxmin(), "ρ с общим рейтингом": float(rho)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Смешивание в гибриде ВКР (hyb_blend): взвешенный МНК по горизонтам
# ---------------------------------------------------------------------------
def blend(ctx, names: dict, fit_split="stack", eval_split="val", es_weeks=6, chunk=96) -> dict:
    """Повторяет hyb_blend из train_hybrid.py: y ≈ Σ β_k·l_k + β_0 по каждому горизонту (вес — норма + 10),
    обучение на периоде stack без последних 6 недель, поправка смещения — на этих 6 неделях.
    names: {"lgbm": имя, "gnn": имя, "chronos": имя} — файлы <имя>__<split>.npz в папке прогнозов."""
    d, fb, fc, H, EPS = ctx.data, ctx.fb, ctx.fc, ctx.H, ctx.EPS
    keys = list(names)

    def load(split):
        pr = {k: fc.load_preds(fc.PREDS / f"{names[k]}__{split}.npz", d) for k in keys}
        o = pr[keys[0]]["origins"]
        for k in keys[1:]:
            o = np.intersect1d(o, pr[k]["origins"])
        row = {k: pd.Series(np.arange(len(pr[k]["origins"])), index=pr[k]["origins"]) for k in keys}
        return pr, o, row

    def design(pr, row, o):
        t = d.target_index(o)
        nm = fb.norm[t]
        den = np.nan_to_num(nm) + EPS
        L = np.stack([np.log((np.clip(pr[k]["yhat"][row[k][o].to_numpy()], 0, None) + EPS) / den) for k in keys], -1)
        return L, fb.r[t], den, nm

    pr, o, row = load(fit_split)
    end = ctx.cf.PERIODS[fit_split][1]
    es_start = int(d.pos[end.normalize() - pd.Timedelta(weeks=es_weeks) + pd.Timedelta(days=1)])
    tr, es = o[o + H - 1 < es_start], o[o >= es_start]
    K = len(keys) + 1
    AtA, Atb = np.zeros((H, K, K)), np.zeros((H, K))
    for i in range(0, len(tr), chunk):
        L, y, w, _ = design(pr, row, tr[i:i + chunk])
        ok = ~np.isnan(y) & np.isfinite(L).all(-1)
        for h in range(H):
            m = ok[:, h]
            A = np.concatenate([L[:, h][m], np.ones((m.sum(), 1))], 1).astype("float64")
            sw = w[:, h][m].astype("float64")
            AtA[h] += A.T @ (A * sw[:, None])
            Atb[h] += A.T @ (sw * y[:, h][m])
    beta = np.stack([np.linalg.solve(AtA[h] + 1e-6 * np.eye(K), Atb[h]) for h in range(H)])
    pred = lambda L: (L * beta[None, :, None, :-1]).sum(-1) + beta[None, :, None, -1]
    yc, pc = np.zeros(H), np.zeros(H)
    for i in range(0, len(es), chunk):
        L, y, w, _ = design(pr, row, es[i:i + chunk])
        ok = ~np.isnan(y) & np.isfinite(L).all(-1)
        p = pred(L)
        yc += np.where(ok, w * np.exp(np.nan_to_num(y)) - EPS, 0).sum((0, 2))
        pc += np.where(ok, np.clip(w * np.exp(p) - EPS, 0, None), 0).sum((0, 2))
    factor = np.clip(yc / np.maximum(pc, 1e-9), 0.9, 1.1)
    # прогноз на eval_split
    pr, o, row = load(eval_split)
    sp = ctx.split(eval_split, 1)
    pos = pd.Series(np.arange(len(sp["origins"])), index=sp["origins"])
    assert pos.reindex(o).notna().all(), "прогнозы вне выборки"
    ae_day, y_day = np.zeros(sp["n_days"]), np.zeros(sp["n_days"])
    for i in range(0, len(o), chunk):
        oo = o[i:i + chunk]
        L, _, den, nm = design(pr, row, oo)
        cnt = den * np.exp(pred(L)) * factor[None, :, None] - EPS
        cnt = np.where(np.isnan(nm), pr["lgbm"]["yhat"][row["lgbm"][oo].to_numpy()] if "lgbm" in pr else 0.0, cnt)
        cnt = np.clip(np.nan_to_num(cnt), 0, None)
        j = pos[oo].to_numpy()
        y, m = sp["y"][j], sp["m"][j]
        np.add.at(ae_day, sp["day_id"][j], np.where(m, np.abs(cnt - y), 0).sum((1, 2)))
        np.add.at(y_day, sp["day_id"][j], np.where(m, y, 0).sum((1, 2)))
    return {"wape": float(ae_day.sum() / y_day.sum()), "ae_day": ae_day, "y_day": y_day, "n_origins": int(len(o)),
            "weights": {k: float(beta[:, j].mean()) for j, k in enumerate(keys)}, "factor_mean": float(factor.mean())}


# ---------------------------------------------------------------------------
# Рисунки
# ---------------------------------------------------------------------------
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 9})
    return plt


COLORS = {"sgd": "#7f7f7f", "momentum": "#8c564b", "nesterov": "#e377c2", "adagrad": "#bcbd22",
          "rmsprop": "#17becf", "adam": "#1f77b4", "adamw": "#d62728", "radam": "#2ca02c"}


def load_curves(df: pd.DataFrame) -> pd.DataFrame:
    cs = []
    for _, r in df.iterrows():
        f = Path(r["dir"]) / f"{r['tag']}.curve.csv"
        if f.exists():
            cs.append(pd.read_csv(f).assign(opt=r["opt"], seed=r["seed"], lr=r["lr"]))
    return pd.concat(cs, ignore_index=True) if cs else pd.DataFrame()


def fig_curves(df, path, target=ol.TARGET_WAPE):
    """Кривые сходимости: потери на обучении, на неделях ранней остановки, WAPE на val (среднее и размах по seed)."""
    plt = _plt()
    c = load_curves(df)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (col, ttl) in zip(axes, [("train_loss", "Потери на обучении (скользящее среднее)"),
                                     ("es_loss", "Потери на неделях ранней остановки"),
                                     ("val_wape", "WAPE на val")]):
        for o in [o for o in ol.OPTS if o in set(c["opt"])]:
            g = c[(c["opt"] == o)].dropna(subset=[col]).groupby("step")[col].agg(["mean", "min", "max"])
            if col == "train_loss":
                g = g.rolling(5, min_periods=1).mean()
            ax.plot(g.index, g["mean"], color=COLORS[o], label=ol.TITLE[o], lw=1.6)
            ax.fill_between(g.index, g["min"], g["max"], color=COLORS[o], alpha=0.12, lw=0)
        ax.set_title(ttl)
        ax.set_xlabel("шаг")
        ax.set_yscale("log")
    axes[2].axhline(target, color="k", ls=":", lw=1)
    axes[0].legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_distribution(df, path, metric="val_wape", title="WAPE на val: 5 seed на метод"):
    plt = _plt()
    order = list(summarize(df).sort_values(metric)["opt"])
    fig, ax = plt.subplots(figsize=(9, 4))
    for i, o in enumerate(order):
        x = df[df["opt"] == o][metric].to_numpy(float)
        m, ci = ci_t(x)
        ax.scatter(np.full(len(x), i) + np.linspace(-0.12, 0.12, len(x)), x, color=COLORS[o], s=22, zorder=3)
        ax.errorbar(i + 0.25, m, yerr=ci, fmt="o", color="k", capsize=3, ms=4)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([ol.TITLE[o] for o in order], rotation=20)
    ax.set_title(title + " (точки — запуски, чёрное — среднее и 95% ДИ)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_ranks(res, path):
    """Диаграмма средних рангов с критической разностью Неменьи."""
    plt = _plt()
    mr = res["mean_rank"]
    fig, ax = plt.subplots(figsize=(9, 2.6))
    ax.hlines(0, 1, len(mr), color="k", lw=1)
    for i, (o, r) in enumerate(mr.items()):
        ax.plot(r, 0, "o", color=COLORS.get(o, "k"), ms=8)
        ax.annotate(ol.TITLE.get(o, o), (r, 0), xytext=(0, 12 + 12 * (i % 3)), textcoords="offset points", ha="center", fontsize=8)
    if "cd" in res:
        ax.hlines(-0.35, mr.min(), mr.min() + res["cd"], color="r", lw=2)
        ax.annotate(f"CD = {res['cd']:.2f}", (mr.min(), -0.35), xytext=(0, -12), textcoords="offset points", color="r", fontsize=8)
        ax.set_title(f"Средние ранги по seed (1 — лучший). Фридман p = {res['friedman_p']:.4f}")
    ax.set_ylim(-0.8, 1.2)
    ax.set_yticks([])
    ax.grid(False)
    ax.set_xlabel("средний ранг по WAPE на val")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_pareto(summ, path, sel=None):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7, 4.6))
    sz = 60 + 600 * (summ["val_wape_std"] / max(summ["val_wape_std"].max(), 1e-12))
    for (_, r), s in zip(summ.iterrows(), sz):
        ax.scatter(r["steps_to_target"], r["val_wape"], s=s, color=COLORS[r["opt"]], alpha=0.75,
                   edgecolor="k" if r["opt"] == sel else "none", lw=2)
        ax.annotate(ol.TITLE[r["opt"]], (r["steps_to_target"], r["val_wape"]), xytext=(6, 4), textcoords="offset points", fontsize=8)
    ax.set_xlabel("шагов до WAPE ≤ 0,100 на val (не достиг — весь бюджет)")
    ax.set_ylabel("WAPE на val, среднее по seed")
    ax.set_title("Качество — скорость — разброс (площадь круга — ст. откл. по seed)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_lr(df_tune, path):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for o in ol.OPTS:
        g = df_tune[(df_tune["opt"] == o) & df_tune["ok"].astype(bool)].sort_values("lr")
        if len(g):
            ax.plot(g["lr"], g["best_es"], "o-", color=COLORS[o], label=ol.TITLE[o])
            bad = g[g["unstable"].astype(bool)]
            ax.plot(bad["lr"], bad["best_es"], "x", color="k", ms=9)
    if len(df_tune):
        ax.axhline(df_tune["zero_es"].dropna().iloc[0], color="k", ls=":", lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("скорость обучения")
    ax.set_ylabel("потери на неделях ранней остановки")
    ax.set_title("Чувствительность к скорости обучения (× — нестабильный запуск, пунктир — прогноз «норма»)")
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_heat(table: pd.DataFrame, path, title, fmt="{:.3f}", rank_rows=True):
    """Тепловая карта: строки — режимы или сценарии, столбцы — методы; цвет — ранг метода в строке."""
    plt = _plt()
    cols = [c for c in ol.OPTS if c in table.columns]
    V = table[cols].to_numpy(float)
    C = np.argsort(np.argsort(V, 1), 1) if rank_rows else V
    fig, ax = plt.subplots(figsize=(1.1 * len(cols) + 3.5, 0.36 * len(table) + 1.6))
    ax.imshow(C, cmap="RdYlGn_r", aspect="auto")
    for i in range(V.shape[0]):
        for j in range(V.shape[1]):
            ax.text(j, i, fmt.format(V[i, j]) if np.isfinite(V[i, j]) else "—", ha="center", va="center", fontsize=7)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([ol.TITLE[c] for c in cols], rotation=25, ha="right")
    ax.set_yticks(range(len(table)))
    ax.set_yticklabels(table.index)
    ax.grid(False)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_noise(noise: pd.DataFrame, path):
    """Шум градиента: σ² от размера батча, зависимость соседних батчей, усреднение по цепочке."""
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    cks = list(dict.fromkeys(noise["ckpt"]))
    cm = plt.get_cmap("viridis")
    for i, ck in enumerate(cks):
        g = noise[(noise["ckpt"] == ck)]
        col = cm(i / max(len(cks) - 1, 1))
        a = g[g["mode"] == "iid"].sort_values("batch")
        axes[0].plot(a["batch"], a["noise_var"], "o-", color=col, label=ck)
        for mode, ls in (("iid", "--"), ("seq", "-")):
            r = g[g["mode"] == mode]
            r = r[r["batch"] == 8]
            if len(r):
                ac = json.loads(r["ac"].iloc[0])
                axes[1].plot(range(1, len(ac) + 1), ac, ls, color=col, marker="o", ms=3)
        for mode, ls in (("iid", "--"), ("seq", "-")):
            v1 = g[(g["mode"] == mode) & (g["batch"] == 8)]["noise_var"].mean()
            ys = [v1] + [g[g["mode"] == f"{mode}_mean{m}"]["noise_var"].mean() for m in (4, 16)]
            axes[2].plot([1, 4, 16], ys, ls, color=col, marker="o", ms=3)
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("размер батча")
    axes[0].set_title("Дисперсия шума градиента σ² (случайные батчи)")
    axes[0].legend(fontsize=7)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xlabel("сдвиг, батчей")
    axes[1].set_title("Косинус между шумом соседних батчей\n(сплошная — по времени, пунктир — случайные)")
    axes[2].set_xscale("log", base=2)
    axes[2].set_yscale("log")
    axes[2].set_xlabel("усреднено батчей m")
    axes[2].set_title("σ² среднего по m батчам\n(независимые: падает как 1/m)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
