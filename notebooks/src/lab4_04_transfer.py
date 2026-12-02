# %% [markdown]
# # ЛР4 · lab4_04 — перенос лучшего оптимизатора в модель ВКР
#
# Задание 4 (протокол: разд. 10). **Accelerator:** GPU T4 ×2. **Internet:** да. Время: ~6–7 ч.
# **Inputs:** датасет ВКР, выводы `lab4-00-data`, `lab4-02-main`; *необязательно* — вывод ноутбука 16 ВКР (гибрид)
# с прогнозами `lgbm_final`, `chronos2`, `gnn_od_in` на stack и val.
#
# Сеть `gnn_od_in` обучается **по протоколу ВКР** (до 40 эпох по 2 400 точек, остановка после 5 эпох без улучшения,
# прогноз на все точки val) с разными оптимизаторами:
#
# | группа | что это | seed |
# |---|---|---|
# | `vkr_adamw` | как в ВКР: AdamW, lr 1e-3, постоянный шаг | 42, 1, 2, 3, 4 |
# | `vkr_<выбранный>` | выбранный оптимизатор с подобранной скоростью, остальное как в ВКР | 42, 1, 2, 3, 4 |
# | `sched_<выбранный>` | выбранный оптимизатор, 9 000 шагов, разогрев + косинус (расписание ЛР4) | 42, 1, 2 |
# | `vkr_<контраст>` | лучший метод другого семейства | 42, 1, 2 |
# | `none_adamw` | та же сеть без графа (`gnn_none`), как в ВКР — проверка H2 на 5 seed | 42, 1, 2, 3, 4 |
#
# Затем — гибрид ВКР (`hyb_blend`) с заменой графовой сети (2 seed), если подключён вывод ноутбука 16.
# test не используется. **Output:** папка `transfer/`, `transfer_summary.csv`, `transfer_pairs.csv`, `h2_seed.json`,
# `hybrid.csv`.

# %%
#HEAD
RUNS = OUT / "transfer"
sel = json.loads(Path(_find("selection.json"), "selection.json").read_text(encoding="utf-8"))
tuned = sel["lr"]
S, C = sel["selected"], sel["contrast"] or ("momentum" if ol.FAMILY[sel["selected"]] == "adaptive" else "adamw")
ST = [int(x) for x in os.environ.get("LAB4_SEEDS_T", "42,1,2,3,4").split(",")]
b = ol.budget()
same = S == "adamw" and abs(tuned[S] - 1e-3) < 1e-12        # выбранный совпал с настройкой ВКР
G_SEL = "vkr_adamw" if same else f"vkr_{S}"
print("выбранный:", S, tuned[S], "| контраст:", C, tuned[C], "| совпал с ВКР:", same)


def job(group, seed, **kw):
    return {**kw, "seed": seed, "tag": f"tr__{group}__s{seed}", "group": group}


jobs = [job("vkr_adamw", s, **ol.vkr_protocol(opt="adamw", lr=1e-3)) for s in ST]
if not same:
    jobs += [job(G_SEL, s, **ol.vkr_protocol(opt=S, lr=tuned[S])) for s in ST]
per = b["per_epoch_vkr"] // 8
jobs += [job(f"sched_{S}", s, opt=S, lr=tuned[S], steps=int(0.75 * b["epochs_vkr"]) * per, eval_every=per, channels=b["channels"],
             full_eval=True, eval_splits=["val"]) for s in ST[:3]]
jobs += [job(f"vkr_{C}", s, **ol.vkr_protocol(opt=C, lr=tuned[C])) for s in ST[:3]]
jobs += [job("none_adamw", s, **ol.vkr_protocol(opt="adamw", lr=1e-3, graphs=[])) for s in ST]
# для гибрида: прогнозы на val (сохраняются) и модель до 30.09.2025 с прогнозом периода stack
HYB = ["vkr_adamw"] + ([G_SEL] if not same else [f"sched_{S}"])
HS = ST[:2]
for j in jobs:
    if j["group"] in HYB and j["seed"] in HS:
        j["save_preds"] = f"gnn_{j['group']}_s{j['seed']}"
group_of = {j["tag"]: j.pop("group") for j in jobs}
print("заданий:", len(jobs))

# %%
t0 = time.time()
res = ol.run_jobs(jobs, RUNS)
res["group"] = res["tag"].map(group_of)
print(f"готово за {(time.time() - t0) / 60:.0f} мин; ошибок {int((~res['ok'].astype(bool)).sum())}")
for _, r in res[~res["ok"].astype(bool)].iterrows():
    print(r["tag"], r.get("error"))
res.to_csv(OUT / "transfer_runs.csv", index=False)

# %% [markdown]
# ## Сохранился ли выигрыш при полном бюджете (val, все точки)

# %%
ok = res[res["ok"].astype(bool)]
summ = st.summarize(ok, by="group")
summ.to_csv(OUT / "transfer_summary.csv", index=False)
print(st.md_table(summ[["group", "n", "lr", "val_wape", "val_wape_ci", "val_wape_std", "val_wape_h1", "val_wape_h13-24",
                        "best_es", "time_min", "unstable"]], fmt={"lr": "g", "time_min": ".1f"}))
ep = ok.assign(epochs=ok["steps_done"] / per).groupby("group")["epochs"].mean().round(1)
print("\nсреднее число эпох до остановки:", ep.to_dict())
pairs = st.pairwise_vs(ok[ok["group"] != "none_adamw"], "vkr_adamw", by="group")
pairs.to_csv(OUT / "transfer_pairs.csv", index=False)
if len(pairs):
    print("\nК настройке ВКР (vkr_adamw): разность WAPE, 95% ДИ (seed × блоки дней), p с поправкой Холма")
    print(st.md_table(pairs[["group", "diff", "lo", "hi", "rel_%", "p_holm", "significant", "paired_seeds"]],
                      fmt={"diff": "+.5f", "lo": "+.5f", "hi": "+.5f", "rel_%": "+.2f", "p_holm": ".3f"}))

# %% [markdown]
# ## H2 на пяти seed: граф поездок против сети без графа

# %%
a_, n_ = ok[ok["group"] == "vkr_adamw"].sort_values("seed"), ok[ok["group"] == "none_adamw"].sort_values("seed")
if len(a_) >= 2 and len(n_) >= 2:
    h2 = st.boot_diff(a_, n_, "val")
    xa, xn = a_["val_wape"].to_numpy(), n_["val_wape"].to_numpy()
    h2.update(rel=float(h2["diff"] / xn.mean()), std_graph=float(xa.std(ddof=1)), std_none=float(xn.std(ddof=1)),
              share_pairs_graph_better=float((xa[:, None] < xn[None, :]).mean()),
              wape_graph=xa.tolist(), wape_none=xn.tolist(), seeds=a_["seed"].tolist())
    for k in ("h1", "h2-3", "h13-24"):
        h2[f"rel_{k}"] = float(a_[f"val_wape_{k}"].mean() / n_[f"val_wape_{k}"].mean() - 1)
    (OUT / "h2_seed.json").write_text(json.dumps(h2, indent=1), encoding="utf-8")
    print(json.dumps(h2, indent=1))

# %% [markdown]
# ## Гибрид ВКР с заменённой графовой сетью (если подключён вывод ноутбука 16)

# %%
ctx = ol.Ctx()
PREDS = ctx.fc.PREDS
PREDS.mkdir(parents=True, exist_ok=True)
need = [f"{m}__{s}.npz" for m in ("lgbm_final", "chronos2", "gnn_od_in") for s in ("stack", "val")]
for n in need:
    src = [p for p in ol.find_all(n, roots=("/kaggle/input", os.environ.get("LAB4_VKR16", "/nonexistent")))]
    if src and not (PREDS / n).exists():
        shutil.copy(src[0], PREDS / n)
have = all((PREDS / n).exists() for n in need[:4])
print("прогнозы базовых моделей ВКР:", "найдены" if have else "не найдены — шаг с гибридом пропущен")

# %%
rows = []
if have:
    sj = []
    for j in jobs:
        g = group_of[j["tag"]]
        if g in HYB and j["seed"] in HS:
            sj.append({**j, "until": "pre_stack", "eval_splits": ["stack"], "pred_stride": 2, "full_eval": True,
                       "tag": j["tag"].replace("tr__", "stack__"), "save_preds": j["save_preds"]})
    ol.run_jobs(sj, RUNS)
    base = {"lgbm": "lgbm_final", "chronos": "chronos2"}
    if (PREDS / "gnn_od_in__stack.npz").exists() and (PREDS / "gnn_od_in__val.npz").exists():
        r = st.blend(ctx, {"lgbm": "lgbm_final", "gnn": "gnn_od_in", "chronos": "chronos2"})
        rows.append({"группа": "сеть ВКР (ноутбук 16)", "seed": 42, "WAPE гибрида": r["wape"], **{f"вес {k}": v for k, v in r["weights"].items()}})
        print(f"проверка: hyb_blend с сетью ВКР — WAPE val {r['wape']:.4f} (в ВКР 0,0827)")
    r = st.blend(ctx, base)
    rows.append({"группа": "без графовой сети", "seed": None, "WAPE гибрида": r["wape"], **{f"вес {k}": v for k, v in r["weights"].items()}})
    HB = {}
    for g in HYB:
        for s in HS:
            nm = f"gnn_{g}_s{s}"
            if (PREDS / f"{nm}__stack.npz").exists() and (PREDS / f"{nm}__val.npz").exists():
                r = st.blend(ctx, {"lgbm": "lgbm_final", "gnn": nm, "chronos": "chronos2"})
                HB[(g, s)] = r
                gw = ok[(ok["group"] == g) & (ok["seed"] == s)]["val_wape"]
                rows.append({"группа": g, "seed": s, "WAPE сети": float(gw.iloc[0]) if len(gw) else None, "WAPE гибрида": r["wape"],
                             **{f"вес {k}": v for k, v in r["weights"].items()}})
    hyb = pd.DataFrame(rows)
    hyb["seed"] = hyb["seed"].astype("Int64")
    hyb.to_csv(OUT / "hybrid.csv", index=False)
    print(st.md_table(hyb.assign(seed=hyb["seed"].astype(str).replace("<NA>", "—"))))
    if len(HYB) == 2 and all((g, s) in HB for g in HYB for s in HS):
        rng = np.random.default_rng(0)
        A = np.mean([HB[(HYB[1], s)]["ae_day"] for s in HS], 0)
        B = np.mean([HB[(HYB[0], s)]["ae_day"] for s in HS], 0)
        y = HB[(HYB[0], HS[0])]["y_day"]
        idx = st.block_index(len(y), 7, 2000, rng)
        dd = A[idx].sum(1) / y[idx].sum(1) - B[idx].sum(1) / y[idx].sum(1)
        out = {"a": HYB[1], "b": HYB[0], "diff": float(A.sum() / y.sum() - B.sum() / y.sum()),
               "lo": float(np.quantile(dd, 0.025)), "hi": float(np.quantile(dd, 0.975))}
        (OUT / "hybrid_diff.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print("гибрид:", out)
for p in PREDS.glob("*.npz"):                 # копии прогнозов ВКР в вывод не кладём
    if p.name in need:
        p.unlink()
