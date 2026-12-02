# %% [markdown]
# # ЛР4 · lab4_02 — основное сравнение: 8 оптимизаторов × 5 seed
#
# Задание 3 (протокол: разд. 4–7). **Accelerator:** GPU T4 ×2. **Internet:** да. Время: ~4–5 ч.
# **Inputs:** датасет ВКР, выводы `lab4-00-data`, `lab4-01-tune`.
#
# Одна сеть (`gnn_od_in` из ВКР), одни данные, 3 000 шагов, батч 8, разогрев 5% + косинус, обрезка градиента 5,0,
# weight decay 1e-4. Меняется только оптимизатор и его подобранная скорость обучения. В конце — сводная таблица,
# правило выбора и `selection.json`.
# **Output:** папка `main/` (сводки, кривые, суммы по дням, веса), `main_summary.csv`, `selection.json`.

# %%
#HEAD
RUNS = OUT / "main"
tuned = json.loads(Path(_find("tuned.json"), "tuned.json").read_text(encoding="utf-8"))["lr"]
print(tuned)

# %%
t0 = time.time()
res = ol.run_jobs(ol.jobs_main(tuned), RUNS)
print(f"готово за {(time.time() - t0) / 60:.0f} мин; запусков {len(res)}; ошибок {int((~res['ok'].astype(bool)).sum())}")
for _, r in res[~res["ok"].astype(bool)].iterrows():
    print(r["tag"], r.get("error"))
res.to_csv(OUT / "main_runs.csv", index=False)

# %%
ok = res[res["ok"].astype(bool)]
summ = st.summarize(ok, steps=ol.budget()["steps"])
sc = st.score_table(summ)
sel = st.select(ok, steps=ol.budget()["steps"])
summ.to_csv(OUT / "main_summary.csv", index=False)
sc.to_csv(OUT / "main_score.csv", index=False)
(OUT / "selection.json").write_text(json.dumps(sel, indent=1, ensure_ascii=False), encoding="utf-8")
show = sc[["opt", "lr", "val_wape", "val_wape_ci", "val_wape_std", "test_wape", "steps_to_target", "reached", "time_min",
           "abs_bias", "gpu_mb", "unstable", "admitted", "score"]]
print(st.md_table(show, fmt={"lr": "g", "steps_to_target": ".0f", "time_min": ".1f", "gpu_mb": ".0f", "score": ".3f"}))
print("\nВыбран по правилу:", ol.TITLE[sel["selected"]], "| для контраста (другое семейство):",
      ol.TITLE.get(sel["contrast"], "—"), "| лучший по среднему WAPE:", ol.TITLE[sel["best_by_wape"]],
      "| фронт Парето:", ", ".join(ol.TITLE[o] for o in sel["pareto"]))

# %%
st.fig_curves(ok, OUT / "fig_curves.png")
st.fig_distribution(ok, OUT / "fig_val_wape.png")
rk, _ = st.ranks(ok)
st.fig_ranks(rk, OUT / "fig_ranks.png")
st.fig_pareto(summ, OUT / "fig_pareto.png", sel["selected"])
print("средние ранги:", rk["mean_rank"].round(2).to_dict(), "| Фридман p =", rk.get("friedman_p"))
