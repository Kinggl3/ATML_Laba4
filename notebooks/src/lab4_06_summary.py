# %% [markdown]
# # ЛР4 · lab4_06 — сводка: таблицы и рисунки отчёта
#
# Задания 3–7. **Accelerator:** нет (CPU). **Internet:** да. Время: ~10 мин.
# **Inputs:** выводы **всех** ноутбуков `lab4-00` … `lab4-05` (lab4-05 — необязательно).
#
# Ничего не обучает: собирает журналы запусков, считает доверительные интервалы и критерии, строит рисунки и
# пишет `report_tables.md` — все таблицы отчёта с автоматическими выводами по правилам протокола.
# **Output:** `report_tables.md`, `all_runs.csv`, `unstable_runs.csv`, `fig_*.png`.

# %%
#HEAD
import optstoch as sx
from scipy import stats as ss
T = ol.TITLE
R = []                                              # строки report_tables.md
def say(s=""):
    print(s); R.append(s)
def dirs(*patterns):
    return sorted({p.parent for pat in patterns for p in ol.find_all(pat)})
def load_json(name):
    p = ol.find_file(name)
    return json.loads(p.read_text(encoding="utf-8")) if p else None
def rel(a, b):
    return 100 * (a / b - 1)

tune = ol.collect(dirs("tune__*.json"))
main = ol.collect(dirs("main__*.json"))
stoch = ol.collect(dirs("src__*.json", "order__*.json", "sens__*.json"))
tr = ol.collect(dirs("tr__*.json"))
main = main[main["tag"].str.startswith("main__")] if len(main) else main
okm = main[main["ok"].astype(bool)]
sel, tuned = load_json("selection.json"), load_json("tuned.json")
S = sel["selected"]
C = sel["contrast"] or ("momentum" if ol.FAMILY[S] == "adaptive" else "adamw")
STEPS = int(okm["steps"].max())
print(len(tune), len(main), len(stoch), len(tr), "| выбранный:", S, "| контраст:", C)

# %% [markdown]
# ## Задание 3. Сравнение 8 оптимизаторов

# %%
summ = st.summarize(okm, steps=STEPS)
sc = st.score_table(summ).set_index("opt")
order = list(sc.index)
say("# ЛР4. Таблицы отчёта (собраны автоматически из журналов запусков)\n")
say(f"Сеть `gnn_od_in` ВКР, {STEPS} шагов, батч 8, {okm['seed'].nunique()} seed на метод. WAPE — на общем подсете точек "
    "(каждая 7-я): val — апрель–июнь 2026, test — июль–24.09.2026. ± — 95% t-интервал по seed.\n")
say("## Таблица 1. Качество\n")
t1 = pd.DataFrame([{"Оптимизатор": T[o], "lr": sc.loc[o, "lr"],
                    "WAPE val": f"{sc.loc[o, 'val_wape']:.4f} ± {sc.loc[o, 'val_wape_ci']:.4f}",
                    "ст. откл.": sc.loc[o, "val_wape_std"], "мин–макс": f"{sc.loc[o, 'val_wape_min']:.4f}–{sc.loc[o, 'val_wape_max']:.4f}",
                    "WAPE h1": sc.loc[o, "val_wape_h1"], "WAPE h13–24": sc.loc[o, "val_wape_h13-24"],
                    "WAPE test": f"{sc.loc[o, 'test_wape']:.4f} ± {sc.loc[o, 'test_wape_ci']:.4f}",
                    "test − val": sc.loc[o, "gap_test_val"]} for o in order])
say(st.md_table(t1, fmt={"lr": "g", "test − val": "+.4f"}))
say("\n## Таблица 2. Сходимость, ресурсы, устойчивость, сводный балл\n")
t2 = pd.DataFrame([{"Оптимизатор": T[o], "потери train": sc.loc[o, "train_eval_loss"], "потери ранней остановки": sc.loc[o, "best_es"],
                    f"шагов до WAPE ≤ {ol.TARGET_WAPE:g}": (f"{sc.loc[o, 'steps_to_target']:.0f}" if sc.loc[o, "reached"] else "—")
                    + f" ({int(sc.loc[o, 'reached'])}/{int(sc.loc[o, 'n'])})",
                    "время, мин": sc.loc[o, "time_min"], "с/шаг": sc.loc[o, "s_per_step"], "память GPU, МБ": sc.loc[o, "gpu_mb"],
                    "модуль смещения": sc.loc[o, "abs_bias"], "доля обрезанных шагов": sc.loc[o, "clipped_share"],
                    "нестабильные": f"{int(sc.loc[o, 'unstable'])}/{int(sc.loc[o, 'n'])}", "допущен": bool(sc.loc[o, "admitted"]),
                    "сводный балл": sc.loc[o, "score"]} for o in order])
say(st.md_table(t2, fmt={"потери train": ".5f", "потери ранней остановки": ".5f", "время, мин": ".1f", "с/шаг": ".3f",
                         "память GPU, МБ": ".0f", "доля обрезанных шагов": ".3f", "сводный балл": ".3f"}))
say("\nСводный балл: " + ", ".join(f"{int(100 * w)}% {st.CRIT_TITLE[c]}" for c, w in st.WEIGHTS.items())
    + f"; допуск — не более {st.MAX_UNSTABLE} нестабильного запуска из 5.")
say("\n## Таблица 3. Из чего сложился балл (1 — лучший метод по критерию, 0 — худший)\n")
t3 = sc.reset_index()[["opt"] + [f"s_{c}" for c in st.WEIGHTS] + ["score"]].rename(
    columns={"opt": "Оптимизатор", "score": "балл", **{f"s_{c}": st.CRIT_TITLE[c] for c in st.WEIGHTS}})
t3["Оптимизатор"] = t3["Оптимизатор"].map(T)
say(st.md_table(t3, fmt=".2f"))

# %%
say(f"\n## Таблица 4. Все методы против выбранного ({T[S]}): разность WAPE, бутстреп по seed и блокам дней (7 суток), поправка Холма\n")
P = {}
for split in ("val", "test"):
    P[split] = st.pairwise_vs(okm, S, split=split).set_index("opt")
t4 = pd.DataFrame([{"Оптимизатор": T[o], "Δ val": P["val"].loc[o, "diff"], "95% ДИ val": f"[{P['val'].loc[o, 'lo']:+.4f}; {P['val'].loc[o, 'hi']:+.4f}]",
                    "Δ val, %": P["val"].loc[o, "rel_%"], "p (Холм)": P["val"].loc[o, "p_holm"], "значимо": bool(P["val"].loc[o, "significant"]),
                    "Δ test": P["test"].loc[o, "diff"], "95% ДИ test": f"[{P['test'].loc[o, 'lo']:+.4f}; {P['test'].loc[o, 'hi']:+.4f}]",
                    "значимо на test": bool(P["test"].loc[o, "significant"])} for o in order if o != S])
say(st.md_table(t4, fmt={"Δ val": "+.4f", "Δ test": "+.4f", "Δ val, %": "+.1f", "p (Холм)": ".3f"}))
rk, rkt = st.ranks(okm)
say("\n## Таблица 5. Ранги по seed (1 — лучший WAPE на val)\n")
t5 = rkt.T.reindex(order)
t5.columns = [f"seed {c}" for c in t5.columns]
t5.insert(0, "средний ранг", rk["mean_rank"].reindex(order))
t5.index = pd.Index([T[o] for o in t5.index], name="Оптимизатор")
say(st.md_table(t5, fmt=".1f", index=True))
if "friedman_p" in rk:
    say(f"\nКритерий Фридмана: χ² = {rk['friedman_chi2']:.2f}, p = {rk['friedman_p']:.4f}; критическая разность Неменьи "
        f"(α = 0,05) = {rk['cd']:.2f} ранга при {rk['n_seeds']} seed.")
nsig = int(P["val"]["significant"].sum())
ns = [T[o] for o in P["val"].index if not P["val"].loc[o, "significant"]]
say(f"\n**Автовывод.** По правилу выбран **{T[S]}** (балл {sc.loc[S, 'score']:.3f}); лучший по среднему WAPE на val — "
    f"{T[sel['best_by_wape']]}; фронт Парето (WAPE, разброс, шаги до цели): {', '.join(T[o] for o in sel['pareto'])}. "
    f"Значимо хуже выбранного на val: {nsig} из {len(P['val'])}; неотличимы: {', '.join(ns) if ns else 'нет'}.")
st.fig_curves(okm, OUT / "fig_curves.png")
st.fig_distribution(okm, OUT / "fig_val_wape.png")
st.fig_distribution(okm, OUT / "fig_test_wape.png", "test_wape", "WAPE на test: 5 seed на метод")
st.fig_ranks(rk, OUT / "fig_ranks.png")
st.fig_pareto(summ, OUT / "fig_pareto.png", S)

# %% [markdown]
# ## Задание 6. Скорость сходимости, валидация и обобщение — по отдельности

# %%
say("\n## Таблица 6. Три разных рейтинга (место метода; 1 — лучший)\n")
c = st.load_curves(okm)
half = sorted(c.dropna(subset=["es_loss"])["step"].unique())
half = half[len(half) // 3] if len(half) > 2 else half[-1]
early = c[c["step"] == half].groupby("opt")["es_loss"].mean()
t6 = pd.DataFrame({"скорость: потери ранней остановки на шаге %d" % half: early,
                   "скорость: шагов до цели": summ.set_index("opt")["steps_to_target"],
                   "подгонка: потери train": summ.set_index("opt")["train_eval_loss"],
                   "валидация: потери ранней остановки": summ.set_index("opt")["best_es"],
                   "валидация: WAPE val": summ.set_index("opt")["val_wape"],
                   "обобщение: WAPE test": summ.set_index("opt")["test_wape"]}).reindex(order)
t6r = t6.rank(method="min").astype(int)
t6r.index = pd.Index([T[o] for o in t6r.index], name="Оптимизатор")
say(st.md_table(t6r, index=True))
rho = ss.spearmanr(t6["валидация: WAPE val"], t6["обобщение: WAPE test"])[0]
rho2 = ss.spearmanr(t6.iloc[:, 0], t6["обобщение: WAPE test"])[0]
say(f"\nСогласие рейтингов (ρ Спирмена): val ↔ test {rho:+.2f}; ранняя скорость ↔ test {rho2:+.2f}. "
    f"Разрыв test − val у методов: от {summ['gap_test_val'].min():+.4f} до {summ['gap_test_val'].max():+.4f} "
    "(test — июль–сентябрь, он труднее val у всех моделей ВКР).")

# %% [markdown]
# ## Чувствительность: скорость обучения, размер батча, weight decay

# %%
say("\n## Таблица 7. Подбор скорости обучения (seed 0, укороченный бюджет, потери на неделях ранней остановки)\n")
if len(tune):
    tk = tune[tune["ok"].astype(bool)]
    tt = tk.pivot_table(index="opt", columns="lr", values="best_es").reindex(ol.OPTS)
    un = tk[tk["unstable"].astype(bool)].groupby("opt")["lr"].apply(lambda x: ", ".join(f"{v:g}" for v in sorted(x)))
    rows = []
    for o in ol.OPTS:
        r = tt.loc[o].dropna()
        rows.append({"Оптимизатор": T[o], "сетка lr": ", ".join(f"{v:g}" for v in r.index), "выбрано": tuned["lr"][o],
                     "потери при выбранном": float(r.min()), "худшее / лучшее": float(r.max() / r.min()),
                     "в 10% от лучшего, точек": int((r <= 1.1 * r.min()).sum()), "нестабильно при lr": un.get(o, "—")})
    say(st.md_table(pd.DataFrame(rows), fmt={"выбрано": "g", "потери при выбранном": ".5f", "худшее / лучшее": ".2f"}))
    say(f"\nПрогноз «норма» (нулевое отклонение) даёт потери {float(tk['zero_es'].iloc[0]):.5f}. Расширения сетки: "
        + (", ".join(f"{T[e['метод']]} → {e['добавлено']:g}" for e in tuned.get("extensions", [])) or "не понадобились") + ".")
    st.fig_lr(tune, OUT / "fig_lr.png")

sens = stoch[stoch["tag"].str.startswith("sens__") & stoch["ok"].astype(bool)] if len(stoch) else pd.DataFrame()
if len(sens):
    say("\n## Таблица 8. Чувствительность к размеру батча (то же число примеров) и к weight decay: WAPE val\n")
    rows = []
    for o, g in sens.groupby("opt", sort=False):
        seeds_ = sorted(g["seed"].unique())
        base = okm[(okm["opt"] == o) & okm["seed"].isin(seeds_)]["val_wape"].mean()
        row = {"Оптимизатор": T[o], "seed": len(seeds_), "базовый (батч 8, wd 1e-4)": base}
        for key, lab in (("batch4", "батч 4"), ("batch16", "батч 16"), ("wd0", "wd 0"), ("wd0.01", "wd 1e-2")):
            x = g[g["tag"].str.contains(f"sens__{key}__")]["val_wape"]
            row[lab] = float(x.mean()) if len(x) else np.nan
            row[f"Δ {lab}, %"] = rel(row[lab], base) if len(x) else np.nan
        rows.append(row)
    t8 = pd.DataFrame(rows)
    say(st.md_table(t8, fmt={c: "+.1f" for c in t8.columns if c.startswith("Δ")}))
    noise_sd = float(summ.set_index("opt").loc[[o for o in sens["opt"].unique()], "val_wape_std"].mean())
    say(f"\nДля масштаба: ст. откл. WAPE по seed у этих методов ≈ {noise_sd:.4f} "
        f"({100 * noise_sd / float(summ['val_wape'].mean()):.1f}% от уровня WAPE).")

# %% [markdown]
# ## Задание 5. Стохастический анализ

# %%
src = stoch[stoch["tag"].str.startswith("src__") & stoch["ok"].astype(bool)] if len(stoch) else pd.DataFrame()
if len(src):
    say(f"\n## Таблица 9. Источники случайности по одному ({T[S]}, WAPE val)\n")
    for metric, nm in (("val_wape", "WAPE val"), ("best_es", "потери ранней остановки")):
        vs = st.variance_sources(src, okm, S, metric)
        say(f"*{nm}*\n")
        say(st.md_table(vs, fmt={"среднее": ".5f", "ст. откл.": ".5f", "размах": ".5f", "доля дисперсии, %": ".0f"}) + "\n")
    say("Доля — отношение дисперсии при одном меняющемся источнике к дисперсии по 5 seed основного сравнения "
        "(по 5 запускам оценка грубая; сумма долей не обязана равняться 100%).")

od = stoch[stoch["tag"].str.startswith("order__") & stoch["ok"].astype(bool)] if len(stoch) else pd.DataFrame()
if len(od):
    say("\n## Таблица 10. Порядок данных: случайные точки, блоки по 10 суток, проход по времени (WAPE val)\n")
    rows = []
    for o, g in od.groupby("opt", sort=False):
        seeds_ = sorted(g["seed"].unique())
        base = okm[(okm["opt"] == o) & okm["seed"].isin(seeds_)]
        row = {"Оптимизатор": T[o], "seed": len(seeds_), "случайные точки": float(base["val_wape"].mean())}
        for k, lab in (("block", "блоки"), ("chrono", "по времени")):
            x = g[g["order"] == k]
            row[lab] = float(x["val_wape"].mean())
            row[f"Δ {lab}, %"] = rel(row[lab], row["случайные точки"])
            row[f"нестабильных ({lab})"] = int(x["unstable"].sum())
        rows.append(row)
    t10 = pd.DataFrame(rows)
    say(st.md_table(t10, fmt={c: "+.1f" for c in t10.columns if c.startswith("Δ")}))

noise_f = ol.find_file("grad_noise.csv")
if noise_f:
    noise = pd.read_csv(noise_f)
    say("\n## Таблица 11. Шум градиента по чекпойнтам (батч 8)\n")
    rows = []
    for ck in dict.fromkeys(noise["ckpt"]):
        g = noise[noise["ckpt"] == ck]
        i8 = g[(g["mode"] == "iid") & (g["batch"] == 8)].iloc[0]
        sq = g[g["mode"] == "seq"].iloc[0]
        ii = g[g["mode"] == "iid"].sort_values("batch")
        slope = np.polyfit(np.log(ii["batch"]), np.log(ii["noise_var"]), 1)[0]
        v = lambda m: float(g[g["mode"] == m]["noise_var"].mean())
        rows.append({"чекпойнт": ck.replace("main__", "").replace(".pt", ""), "‖ḡ‖": i8["gbar_norm"], "σ²": i8["noise_var"],
                     "сигнал/шум": i8["snr"], "наклон σ² по батчу": slope, "макс/медиана ‖шума‖": i8["noise_norm_max_over_median"],
                     "эксцесс": i8["noise_norm_kurtosis"], "cos соседних: случайные": i8["ac1"], "cos соседних: по времени": sq["ac1"],
                     "σ²(16 подряд) / σ²(16 случайных)": v("seq_mean16") / max(v("iid_mean16"), 1e-30),
                     "доля dropout в σ²": v("dropout_only") / max(v("iid+dropout"), 1e-30)})
    t11 = pd.DataFrame(rows)
    say(st.md_table(t11, fmt={"‖ḡ‖": ".4f", "σ²": ".4g", "сигнал/шум": ".3f", "наклон σ² по батчу": ".2f", "макс/медиана ‖шума‖": ".1f",
                              "эксцесс": ".1f", "cos соседних: случайные": "+.2f", "cos соседних: по времени": "+.2f",
                              "σ²(16 подряд) / σ²(16 случайных)": ".1f", "доля dropout в σ²": ".3f"}))
    say("\nНаклон −1 — шум падает как 1/B (независимые примеры). cos > 0 у батчей по времени — марковский шум: "
        "усреднение 16 подряд идущих батчей уменьшает шум слабее, чем усреднение 16 случайных.")
    st.fig_noise(noise[noise["ckpt"].str.contains("step")], OUT / "fig_grad_noise.png")

# %%
say("\n## Таблица 12. Режимы временного ряда: WAPE val по режимам (среднее по seed)\n")
reg = st.regime_table(okm, "val")
reg = reg[reg["доля потока, %"] > 0]
overall = summ.set_index("opt")["val_wape"]
t12 = reg.rename(columns=T).rename_axis("режим")
say(st.md_table(t12, fmt={"доля потока, %": ".1f", **{T[o]: ".3f" for o in ol.OPTS}}, index=True))
ag = st.rank_agreement(reg, overall)
ag["лучший"] = ag["лучший"].map(T)
say("\nСогласие рейтинга методов в режиме с общим рейтингом:\n")
say(st.md_table(ag, fmt={"ρ с общим рейтингом": "+.2f"}))
st.fig_heat(reg.drop(columns="доля потока, %"), OUT / "fig_regimes.png", "WAPE val по режимам (цвет — место метода в строке)")
regt = st.regime_table(okm, "test")
regt[regt["доля потока, %"] > 0].to_csv(OUT / "regimes_test.csv")
reg.to_csv(OUT / "regimes_val.csv")

sc_f = ol.find_file("scenarios.csv")
par = load_json("scenario_params.json")
if sc_f:
    scn = pd.read_csv(sc_f)
    say("\n## Таблица 13. Стохастические сценарии уровня дня на val (модели не переобучаются)\n")
    tab = scn.groupby(["scenario", "opt"])["wape"].mean().unstack().reindex(["real"] + list(sx.SCENARIOS))
    names = {"real": "реальные данные", **sx.SCENARIOS}
    t13 = tab[[o for o in order if o in tab.columns]].rename(columns=T)
    t13.index = pd.Index([names[i] for i in t13.index], name="сценарий")
    say(st.md_table(t13, fmt=".4f", index=True))
    ag = st.rank_agreement(tab, tab.loc["real"])
    ag["режим"] = ag["режим"].map(names); ag["лучший"] = ag["лучший"].map(T)
    deg = pd.DataFrame({"рост WAPE выбранного, %": rel(tab[S], tab.loc["real", S]),
                        "разброс по seed выбранного": scn[scn["opt"] == S].groupby("scenario")["wape"].std()}).reindex(tab.index)
    ag = ag.merge(deg.rename(index=names).reset_index().rename(columns={"scenario": "режим", "index": "режим"}), on="режим", how="left")
    say("\n" + st.md_table(ag, fmt={"ρ с общим рейтингом": "+.2f", "рост WAPE выбранного, %": "+.1f", "разброс по seed выбранного": ".4f"}))
    if par:
        ou, ms = par["ou"], par["ms"]
        say(f"\nПараметры (train, обычные дни): OU — φ = {ou['phi']:.2f}, σ_ε = {ou['sigma_eps']:.3f}, стационарное σ = {ou['sigma_stationary']:.3f}, "
            f"полураспад {ou['half_life_days']:.1f} сут; режимы — порог {ms['threshold']}, шоковых дней {ms['n_shock_days']}, "
            f"P(шок | норма) = {ms['p01']:.3f}, P(шок | шок) = {ms['p11']:.2f}, средний шок {ms['mu_shock']:+.2f}"
            + (" (заданы допущением: наблюдений мало)" if ms["assumed"] else "") + f". Проверки: ADF p = {par['tests'].get('adf_p', float('nan')):.3g}, "
            f"ARCH-LM p = {par['tests'].get('arch_lm_p', float('nan')):.3g}.")
    st.fig_heat(tab.rename(index=names), OUT / "fig_scenarios.png", "WAPE val в сценариях (цвет — место метода в строке)", "{:.4f}")

say("\n## Таблица 14. Интервал для разности с AdamW при разной длине блока бутстрепа (val)\n")
ref = "adamw" if S != "adamw" else C
rows = []
for blk in (1, 7, 14):
    r = st.boot_diff(okm[okm["opt"] == S].sort_values("seed"), okm[okm["opt"] == ref].sort_values("seed"), "val", block=blk)
    rows.append({"блок, суток": blk, f"Δ WAPE {T[S]} − {T[ref]}": r["diff"], "нижняя": r["lo"], "верхняя": r["hi"], "ширина": r["hi"] - r["lo"]})
say(st.md_table(pd.DataFrame(rows), fmt="+.5f"))

# %% [markdown]
# ## Задание 4. Перенос

# %%
tsum = ol.find_file("transfer_summary.csv")
if tsum:
    ts, tp = pd.read_csv(tsum), ol.find_file("transfer_pairs.csv")
    say("\n## Таблица 15. Перенос в модель ВКР: `gnn_od_in` по протоколу ВКР, WAPE на всех точках val\n")
    t15 = ts[["group", "n", "lr", "val_wape", "val_wape_ci", "val_wape_std", "val_wape_h1", "val_wape_h13-24", "time_min", "unstable"]].rename(
        columns={"group": "группа", "n": "seed", "val_wape": "WAPE val", "val_wape_ci": "±", "val_wape_std": "ст. откл.",
                 "val_wape_h1": "h1", "val_wape_h13-24": "h13–24", "time_min": "время, мин", "unstable": "нестабильных"})
    say(st.md_table(t15, fmt={"lr": "g", "время, мин": ".1f"}))
    if tp and os.path.getsize(tp) > 5:
        tpd = pd.read_csv(tp)
        say("\nК настройке ВКР (`vkr_adamw`):\n")
        say(st.md_table(tpd[["group", "diff", "lo", "hi", "rel_%", "p_holm", "significant"]].rename(
            columns={"group": "группа", "diff": "Δ WAPE", "lo": "нижняя", "hi": "верхняя", "rel_%": "Δ, %", "p_holm": "p (Холм)", "significant": "значимо"}),
            fmt={"Δ WAPE": "+.5f", "нижняя": "+.5f", "верхняя": "+.5f", "Δ, %": "+.2f", "p (Холм)": ".3f"}))
    say("\nДля сверки: в ВКР `gnn_od_in` (seed 42) — 0,0905, `gnn_none` — 0,0955.")
h2 = load_json("h2_seed.json")
if h2:
    say(f"\n## Таблица 16. Гипотеза H2 ВКР на {len(h2['seeds'])} seed: сеть с графом поездок против сети без графа (val)\n")
    say(st.md_table(pd.DataFrame({"seed": h2["seeds"], "с графом (od_in)": h2["wape_graph"], "без графа": h2["wape_none"]})))
    say(f"\nРазность {h2['diff']:+.4f} ({100 * h2['rel']:+.1f}%), 95% ДИ [{h2['lo']:+.4f}; {h2['hi']:+.4f}] (seed × блоки дней); "
        f"ст. откл. по seed: {h2['std_graph']:.4f} и {h2['std_none']:.4f}; в {100 * h2['share_pairs_graph_better']:.0f}% пар запусков "
        f"сеть с графом лучше. По горизонтам: h1 {100 * h2['rel_h1']:+.1f}%, h2–3 {100 * h2['rel_h2-3']:+.1f}%, h13–24 {100 * h2['rel_h13-24']:+.1f}%. "
        "В ВКР на одном seed было −5,3% (h1 −7,9%).")
hf = ol.find_file("hybrid.csv")
if hf:
    say("\n## Таблица 17. Гибрид ВКР (`hyb_blend`) с заменённой графовой сетью, val\n")
    hyb = pd.read_csv(hf)
    hyb["seed"] = hyb["seed"].map(lambda x: "—" if pd.isna(x) else str(int(x)))
    say(st.md_table(hyb))
    hd = load_json("hybrid_diff.json")
    if hd:
        say(f"\nРазность WAPE гибрида ({hd['a']} − {hd['b']}, среднее по seed): {hd['diff']:+.5f}, 95% ДИ по блокам дней "
            f"[{hd['lo']:+.5f}; {hd['hi']:+.5f}].")
l2 = ol.find_file("lab2_summary.csv")
if l2:
    say("\n## Таблица 18. Перенос в модель ЛР2 (M4 gated fusion, прогноз провалов спроса), 5 seed\n")
    say(st.md_table(pd.read_csv(l2), fmt={"lr": "g", "эпох": ".1f", "время, с": ".0f", "Δ test к настройке ЛР2": "+.4f"}))

# %% [markdown]
# ## Задание 7. Журнал запусков и нестабильные запуски

# %%
allr = pd.concat([x for x in (tune, main, stoch, tr) if len(x)], ignore_index=True)
allr.drop(columns=["trace", "dir"], errors="ignore").to_csv(OUT / "all_runs.csv", index=False)
bad = allr[(~allr["ok"].astype(bool)) | allr["unstable"].fillna(False).astype(bool)]
cols = [c for c in ["tag", "opt", "lr", "seed", "steps_done", "nonfinite_steps", "flag_nonfinite", "flag_collapse", "flag_no_learning",
                    "best_es", "final_es", "zero_es", "val_wape", "error"] if c in bad.columns]
bad[cols].to_csv(OUT / "unstable_runs.csv", index=False)
say(f"\n## Таблица 19. Журнал: всего запусков {len(allr)}, из них с ошибкой {int((~allr['ok'].astype(bool)).sum())}, "
    f"нестабильных {int(allr['unstable'].fillna(False).astype(bool).sum())}\n")
stage = allr["tag"].str.split("__").str[0].map({"tune": "подбор lr", "main": "основное сравнение", "src": "источники случайности",
                                                 "order": "порядок данных", "sens": "чувствительность", "tr": "перенос (ВКР)",
                                                 "stack": "перенос (stack для гибрида)"})
g = allr.assign(этап=stage).groupby("этап", sort=False)
say(st.md_table(pd.DataFrame({"запусков": g.size(), "нестабильных": g["unstable"].apply(lambda x: int(x.fillna(False).astype(bool).sum())),
                              "GPU-часов": g["time_train_s"].sum() / 3600}), fmt={"GPU-часов": ".1f"}, index=True))
if len(bad):
    say("\nНестабильные запуски (признаки: нечисловые потери; потери в конце > 1,5 × лучших; не лучше прогноза «норма»):\n")
    say(st.md_table(bad[cols].head(60), fmt={"lr": "g", "best_es": ".5f", "final_es": ".5f", "zero_es": ".5f"}))
say(f"\nОкружение: torch {allr['torch'].dropna().iloc[0]}, {allr['gpu'].dropna().iloc[0]}; код ВКР — {ol.VKR_COMMIT[:7]}.")
(OUT / "report_tables.md").write_text("\n".join(R), encoding="utf-8")
for p in ol.find_all("fig_*.png", roots=("/kaggle/input",)) + ol.find_all("*.md", roots=("/kaggle/input",)):
    if not (OUT / p.name).exists() and p.name != "report_tables.md":
        shutil.copy(p, OUT / p.name)
print("готово:", sorted(p.name for p in OUT.iterdir()))
