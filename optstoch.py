"""
ЛР4, задание 5. Стохастический анализ.

1. Шум градиента в фиксированной точке θ (чекпойнт): разброс мини-батч-градиентов вокруг среднего,
   отношение сигнал/шум, зависимость от размера батча, тяжесть хвостов, вклад dropout и — главное для
   временного ряда — зависимость соседних батчей при обходе данных по времени (марковский шум).
2. Сценарии: общегородской уровень дня как процесс Орнштейна—Уленбека (AR(1) по дням) и как марковская цепь
   с двумя режимами (обычный день / шок). Параметры оцениваются по обучающему периоду, шоки накладываются
   на период val, обученные модели оцениваются без переобучения.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import optlab as ol


# ---------------------------------------------------------------------------
# Шум градиента
# ---------------------------------------------------------------------------
def _grad(ctx, model, fixed, dyn, origins):
    """Градиент функции потерь по всем параметрам на одном батче (float32, без AMP)."""
    torch = ctx.torch
    b = ctx.tb.batch(origins, "actual")
    dev = ctx.device
    sup = fixed + ([dyn[b["slice"].to(dev)]] if dyn is not None else [])
    model.zero_grad(set_to_none=True)
    loss = ctx.tg.wmse(model(b["x"].to(dev), b["fut"].to(dev), ctx.static, sup).float(), b["y"].to(dev), b["w"].to(dev))
    loss.backward()
    g = torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])
    return g.detach(), float(loss)


def _set_mode(model, dropout: bool):
    """BatchNorm всегда по накопленным статистикам; dropout включается отдельно."""
    model.eval()
    if dropout:
        for m in model.modules():
            if m.__class__.__name__ == "Dropout":
                m.train()


def _stats(G, gbar=None):
    """G: (K, P) градиенты. Шум — отклонения от среднего (или от заданного gbar)."""
    K = G.shape[0]
    own = gbar is None
    gbar = G.mean(0) if own else gbar
    D = G - gbar
    dn = D.norm(dim=1)
    sig2 = float((dn ** 2).sum() / (K - 1 if own else K))
    gb2 = float(gbar.norm() ** 2)
    z = dn / dn.mean()
    out = {"grad_norm_mean": float(G.norm(dim=1).mean()), "gbar_norm": gb2 ** 0.5, "noise_var": sig2,
           "snr": gb2 / max(sig2, 1e-30), "noise_norm_max_over_median": float(dn.max() / dn.median()),
           "noise_norm_kurtosis": float(((z - z.mean()) ** 4).mean() / (z.var(unbiased=False) ** 2 + 1e-30))}
    return out, D


def _autocorr(D, max_lag=8):
    """Средний косинус между шумом батча k и батча k+lag."""
    Dn = D / D.norm(dim=1, keepdim=True).clamp_min(1e-30)
    return [float((Dn[:-lag] * Dn[lag:]).sum(1).mean()) for lag in range(1, max_lag + 1)]


def grad_noise(ctx, ckpt_path, K=48, batches=(2, 4, 8, 16), n_chains=3, seed=0):
    """Измерения шума градиента в одной точке. Возвращает список строк (длинная таблица)."""
    torch = ctx.torch
    model, fixed, dyn, cfg, _ = ol.load_model(ctx, ckpt_path)
    tr, _ = ctx.train_origins(cfg["until"], cfg["hist"])
    rng = np.random.default_rng(seed)
    rows = []
    _set_mode(model, dropout=False)
    # 1) случайные батчи разного размера (как в обучении): σ² ~ 1/B, если примеры независимы
    ref = None
    for B in batches:
        G = torch.stack([_grad(ctx, model, fixed, dyn, rng.choice(tr, B, replace=False))[0] for _ in range(K)])
        st, D = _stats(G)
        ac = _autocorr(D, 4)
        rows.append({"mode": "iid", "batch": B, **st, "ac1": ac[0], "ac": json.dumps(ac)})
        if B == max(batches):
            ref = G.mean(0)                                    # лучшая оценка полного градиента
        del G, D
    # 2) батчи подряд по времени: батч k — 8 соседних часов, следующий батч — следующие 8 часов
    B = 8
    acs, sts = [], []
    for c in range(n_chains):
        s = int(rng.integers(0, len(tr) - K * B))
        G = torch.stack([_grad(ctx, model, fixed, dyn, tr[s + k * B:s + (k + 1) * B])[0] for k in range(K)])
        st, D = _stats(G, ref)
        sts.append(st)
        acs.append(_autocorr(D, 8))
        # среднее по цепочке из m батчей: при независимости дисперсия падает как 1/m
        for m in (4, 16):
            Gm = G[:K // m * m].reshape(K // m, m, -1).mean(1)
            v = float(((Gm - ref).norm(dim=1) ** 2).mean())
            rows.append({"mode": f"seq_mean{m}", "batch": B, "noise_var": v, "chain": c})
        del G, D
    ac = np.mean(acs, 0).tolist()
    rows.append({"mode": "seq", "batch": B, **{k: float(np.mean([s[k] for s in sts])) for k in sts[0]},
                 "ac1": ac[0], "ac": json.dumps(ac)})
    # 3) те же средние по m случайным батчам — для сравнения с цепочкой по времени
    G = torch.stack([_grad(ctx, model, fixed, dyn, rng.choice(tr, B, replace=False))[0] for _ in range(K)])
    for m in (4, 16):
        Gm = G[:K // m * m].reshape(K // m, m, -1).mean(1)
        rows.append({"mode": f"iid_mean{m}", "batch": B, "noise_var": float(((Gm - ref).norm(dim=1) ** 2).mean())})
    del G
    # 4) вклад dropout: один и тот же батч, разные маски
    _set_mode(model, dropout=True)
    vs = []
    for _ in range(4):
        o = rng.choice(tr, B, replace=False)
        G = torch.stack([_grad(ctx, model, fixed, dyn, o)[0] for _ in range(12)])
        vs.append(_stats(G)[0]["noise_var"])
    rows.append({"mode": "dropout_only", "batch": B, "noise_var": float(np.mean(vs))})
    # 5) полный шум обучения: случайные батчи + dropout
    G = torch.stack([_grad(ctx, model, fixed, dyn, rng.choice(tr, B, replace=False))[0] for _ in range(K)])
    st, _ = _stats(G)
    rows.append({"mode": "iid+dropout", "batch": B, **st})
    model.zero_grad(set_to_none=True)
    for r in rows:
        r["ckpt"] = Path(ckpt_path).name
    return rows


def window_overlap(ctx, per_epoch=2400, n_rep=20, seed=0):
    """Аналог проверки дубликатов: насколько пересекаются окна истории у точек одной эпохи обучения."""
    tr, _ = ctx.train_origins("train")
    rng = np.random.default_rng(seed)
    h = ctx.hist
    near, share = [], []
    for _ in range(n_rep):
        o = np.sort(rng.choice(tr, size=min(per_epoch, len(tr)), replace=False))
        gap = np.diff(o)
        near.append(float((np.minimum(np.r_[gap, 1e9], np.r_[1e9, gap]) < h).mean()))
        share.append(float(np.clip(1 - np.minimum(np.r_[gap, 1e9], np.r_[1e9, gap]) / h, 0, 1).mean()))
    return {"train_origins": int(len(tr)), "per_epoch": int(per_epoch), "hist": int(h),
            "share_origins_with_overlapping_neighbor": float(np.mean(near)),
            "mean_overlap_with_nearest": float(np.mean(share)),
            "adjacent_origins_overlap": (h - 1) / h, "adjacent_targets_overlap": (ctx.H - 1) / ctx.H}


# ---------------------------------------------------------------------------
# Сценарии: уровень дня по городу
# ---------------------------------------------------------------------------
def daily_city_level(ctx, split="train"):
    """z_d = log(Σ входов / Σ нормы) по городу за день; признак «обычный день» (без праздников и событий)."""
    d, fb = ctx.data, ctx.fb
    a, b = d.split_bounds(split)
    a = max(a, int(d.pos[ctx.tg.TRAIN_START]))
    ok = d.open[a:b + 1] & ~np.isnan(fb.norm[a:b + 1])
    y = np.where(ok, d.y[a:b + 1], 0).sum(1)
    n = np.where(ok, np.nan_to_num(fb.norm[a:b + 1]), 0).sum(1)
    day = d.index[a:b + 1].normalize()
    g = pd.DataFrame({"y": y, "n": n}, index=day).groupby(level=0).sum()
    cov = d.cov.iloc[a:b + 1]
    sp = cov[["is_holiday", "is_day_before_holiday", "is_day_after_holiday", "xmas_week", "is_city_event"]].max(axis=1)
    g["special"] = sp.groupby(day).max().reindex(g.index).to_numpy() > 0
    g["z"] = np.log((g["y"] + 1) / (g["n"] + 1))
    return g


def calibrate(ctx, shock_thr=-0.10) -> dict:
    """Параметры сценариев по обучающему периоду. Допущения — в PROTOCOL.md, разд. 9."""
    g = daily_city_level(ctx, "train")
    z = g["z"].to_numpy()
    ordn = ~g["special"].to_numpy()
    pair = ordn[1:] & ordn[:-1]
    z0, z1 = z[:-1][pair], z[1:][pair]
    mu = float(z[ordn].mean())
    phi = float(np.corrcoef(z0, z1)[0, 1])
    eps = (z1 - mu) - phi * (z0 - mu)
    sig = float(eps.std())
    shock = (z < shock_thr) & ordn
    s0, s1 = shock[:-1][pair], shock[1:][pair]
    n_shock = int(shock.sum())
    p01 = float(s1[~s0].mean()) if (~s0).any() else 0.0
    p11 = float(s1[s0].mean()) if s0.any() else 0.0
    assumed = n_shock < 5                                  # мало наблюдений — параметры шока задаются допущением
    par = {"n_days": int(len(z)), "n_ordinary": int(ordn.sum()), "mu": mu,
           "ou": {"phi": phi, "sigma_eps": sig, "theta_per_day": float(-np.log(max(phi, 1e-6))),
                  "sigma_stationary": float(sig / np.sqrt(max(1 - phi ** 2, 1e-6))),
                  "half_life_days": float(np.log(0.5) / np.log(max(phi, 1e-6)))},
           "ms": {"threshold": shock_thr, "n_shock_days": n_shock, "assumed": bool(assumed),
                  "p01": 0.02 if assumed else p01, "p11": 0.30 if assumed else p11,
                  "mu_shock": -0.20 if assumed else float(z[shock].mean()),
                  "sigma_shock": 0.08 if assumed else float(z[shock].std()),
                  "sigma_normal": float(z[ordn & ~shock].std())}}
    try:                                                   # проверки допущений: стационарность и ARCH-эффект
        from statsmodels.stats.diagnostic import het_arch
        from statsmodels.tsa.stattools import adfuller
        par["tests"] = {"adf_p": float(adfuller(z[ordn])[1]), "arch_lm_p": float(het_arch(eps, nlags=7)[1])}
    except Exception as e:
        par["tests"] = {"error": repr(e)}
    k = np.arange(1, 8)
    par["acf_1_7"] = [float(np.corrcoef(z[:-i][ordn[i:] & ordn[:-i]], z[i:][ordn[i:] & ordn[:-i]])[0, 1]) for i in k]   # обычные дни
    return par


SCENARIOS = {
    "ou": "OU, параметры train",
    "ou_x2": "OU, волатильность ×2",
    "ms": "марковские режимы, параметры train",
    "ms_stress": "марковские режимы: шоки вдвое глубже и дольше",
}


def simulate(par, kind, n_days, rng) -> np.ndarray:
    """Траектория добавочного лог-уровня дня z_d (0 — нет изменения)."""
    ou, ms = par["ou"], par["ms"]
    z = np.zeros(n_days)
    if kind in ("ou", "ou_x2"):
        k = 2.0 if kind == "ou_x2" else 1.0
        x = rng.normal(0, ou["sigma_stationary"] * k)
        for d in range(n_days):
            x = ou["phi"] * x + rng.normal(0, ou["sigma_eps"] * k)
            z[d] = x
    elif kind in ("ms", "ms_stress"):
        stress = kind == "ms_stress"
        p01 = ms["p01"] * (2 if stress else 1)
        p11 = min(0.9, ms["p11"] + (0.3 if stress else 0))
        mu_s = ms["mu_shock"] * (2 if stress else 1)
        s = False
        for d in range(n_days):
            s = rng.random() < (p11 if s else p01)
            z[d] = rng.normal(mu_s, ms["sigma_shock"]) if s else 0.0
    else:
        raise ValueError(kind)
    return z


def apply_scenario(ctx, z, split="val"):
    """Контекст, в котором входы всех станций в дни выборки умножены на exp(z_d)."""
    d = ctx.data
    a, b = d.split_bounds(split)
    day = d.index[a:b + 1].normalize()
    ud = day.unique()
    assert len(z) == len(ud)
    mult = np.exp(pd.Series(z, index=ud)[day].to_numpy())
    y = d.y.copy()
    y[a:b + 1] *= mult[:, None].astype("float32")
    return ol.with_y(ctx, y)


def eval_models(ctx, ckpts: dict, split="val", bs=16) -> pd.DataFrame:
    """WAPE сохранённых моделей на выборке (общий подсет точек) в данном контексте."""
    sp = ctx.split(split, ctx.fc.STRIDE_COMMON)
    rows = []
    for tag, path in ckpts.items():
        model, fixed, dyn, cfg, factor = ol.load_model(ctx, path)
        P = ol.predict_log(ctx, model, sp["origins"], "forecast", fixed, dyn, bs)
        p = ctx.to_counts(P, sp["origins"], factor)
        m, _, _ = ol.metrics(ctx, p, sp)
        rows.append({"tag": tag, "opt": cfg["opt"], "seed": cfg["seed"], "wape": m["wape"], "bias": m["bias"],
                     "wape_h1": m["wape_h1"], "wape_h13-24": m["wape_h13-24"]})
    return pd.DataFrame(rows)


def run_scenarios(ctx, ckpts: dict, par: dict, n_paths=2, seed=0, log=print) -> pd.DataFrame:
    """Все сценарии × траектории; первая строка — реальные данные (без шоков)."""
    out = [eval_models(ctx, ckpts).assign(scenario="real", path=0)]
    n_days = ctx.split("val", ctx.fc.STRIDE_COMMON)["n_days"]
    a, b = ctx.data.split_bounds("val")
    n_all = len(ctx.data.index[a:b + 1].normalize().unique())
    for kind in SCENARIOS:
        for p in range(n_paths):
            rng = np.random.default_rng(seed * 1000 + p)          # одна и та же случайность для всех сценариев
            z = simulate(par, kind, n_all, rng)
            c2 = apply_scenario(ctx, z, "val")
            out.append(eval_models(c2, ckpts).assign(scenario=kind, path=p, z_std=float(z.std()), z_min=float(z.min()),
                                                     shock_days=int((z < par["ms"]["threshold"]).sum())))
            log(f"сценарий {kind}, траектория {p}: дней {n_days}, шоковых {int((z < par['ms']['threshold']).sum())}, "
                f"средний WAPE {out[-1]['wape'].mean():.4f}")
            del c2
    return pd.concat(out, ignore_index=True)
