# %% [markdown]
# # ЛР4 · lab4_01 — подбор скорости обучения (одинаковая процедура для всех 8 методов)
#
# Задание 3 (протокол: разд. 5). **Accelerator:** GPU T4 ×2. **Internet:** да. Время: ~2 ч.
# **Inputs:** датасет ВКР, вывод `lab4-00-data`.
#
# Для каждого метода — 5 значений скорости обучения (шаг ×3), seed 0, 1 200 шагов, та же сеть и то же расписание
# шага, что в основном сравнении. Критерий — потери на неделях ранней остановки (последние 8 недель train);
# val и test не используются. Если лучшее значение на краю сетки, сетка расширяется на одну точку (до двух раз).
# **Output:** `tuned.json`, `tune_table.csv`, `fig_lr.png`, папка `tune/` с журналами запусков.

# %%
#HEAD
RUNS = OUT / "tune"

# %%
t0 = time.time()
grid = {o: list(v) for o, v in ol.LR_GRID.items()}
log = []
for rnd in range(3):
    res = ol.run_jobs(ol.jobs_tune(grid), RUNS)
    ext = {}
    for o in ol.OPTS:
        g = res[(res["opt"] == o) & res["ok"].astype(bool) & ~res["unstable"].fillna(True).astype(bool)].sort_values("lr")
        if not len(g):
            g = res[(res["opt"] == o) & res["ok"].astype(bool)].sort_values("lr")
        best = float(g.loc[g["best_es"].idxmin(), "lr"]) if len(g) else None
        if best is not None and best == max(grid[o]):
            ext[o] = ol.next_lr(best, up=True)
        elif best is not None and best == min(grid[o]):
            ext[o] = ol.next_lr(best, up=False)
    if not ext or rnd == 2:
        break
    for o, lr in ext.items():
        grid[o] = sorted(grid[o] + [lr])
        log.append({"раунд": rnd + 1, "метод": o, "добавлено": lr})
    print("расширение сетки:", ext)
print(f"готово за {(time.time() - t0) / 60:.0f} мин; запусков {len(res)}; ошибок {int((~res['ok'].astype(bool)).sum())}")
for _, r in res[~res["ok"].astype(bool)].iterrows():
    print(r["tag"], r.get("error"))

# %%
ok = res[res["ok"].astype(bool)].copy()
tab = ok.pivot_table(index="opt", columns="lr", values="best_es").reindex(ol.OPTS)
tab.to_csv(OUT / "tune_table.csv")
print("Потери на неделях ранней остановки (меньше — лучше); прогноз «норма» =", round(float(ok["zero_es"].iloc[0]), 5))
print(tab.round(5).to_string(na_rep=""))
tuned, rows = {}, []
for o in ol.OPTS:
    g = ok[ok["opt"] == o]
    stable = g[~g["unstable"].astype(bool)]
    use = stable if len(stable) else g
    b = use.loc[use["best_es"].idxmin()]
    tuned[o] = float(b["lr"])
    rows.append({"метод": ol.TITLE[o], "сетка": ", ".join(f"{x:g}" for x in sorted(g["lr"])), "выбрано": float(b["lr"]),
                 "потери": float(b["best_es"]), "нестабильных в сетке": int(g["unstable"].sum()),
                 "на краю сетки": bool(b["lr"] in (g["lr"].min(), g["lr"].max()))})
t = pd.DataFrame(rows)
t.to_csv(OUT / "tune_selected.csv", index=False)
print(st.md_table(t, fmt={"выбрано": "g", "потери": ".5f"}))
(OUT / "tuned.json").write_text(json.dumps({"lr": tuned, "grid": grid, "extensions": log, "steps": ol.budget()["steps_tune"],
                                           "seed": ol.SEED_TUNE}, indent=1, ensure_ascii=False), encoding="utf-8")
res.drop(columns=[c for c in res.columns if c in ("trace",)], errors="ignore").to_csv(OUT / "tune_runs.csv", index=False)
st.fig_lr(res, OUT / "fig_lr.png")
print(json.dumps(tuned, indent=1))
