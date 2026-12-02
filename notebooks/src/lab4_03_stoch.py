# %% [markdown]
# # ЛР4 · lab4_03 — стохастический анализ, часть 1: запуски обучения
#
# Задание 5 (протокол: разд. 8). **Accelerator:** GPU T4 ×2. **Internet:** да. Время: ~6 ч.
# **Inputs:** датасет ВКР, выводы `lab4-00-data`, `lab4-02-main`.
#
# 1. Источники случайности по одному: только инициализация / только порядок батчей / только dropout / повтор.
# 2. Порядок данных: блоки по времени и проход по времени вместо случайных точек (марковский шум на практике).
# 3. Чувствительность к размеру батча и weight decay (к скорости обучения — в lab4_01).
#
# Шум градиента и сценарии — в `lab4_03b_noise` (можно запускать одновременно с этим ноутбуком).
# **Output:** папка `stoch/`, `stoch_runs.csv`.

# %%
#HEAD
import optstoch as sx
RUNS = OUT / "stoch"
sel = json.loads(Path(_find("selection.json"), "selection.json").read_text(encoding="utf-8"))
tuned = sel["lr"]
S, C = sel["selected"], sel["contrast"] or ("momentum" if ol.FAMILY[sel["selected"]] == "adaptive" else "adamw")
pair = {S: tuned[S], C: tuned[C]}
print("выбранный:", S, "| контраст:", C, "|", pair)

# %% [markdown]
# ## 1–3. Запуски: источники случайности, порядок данных, чувствительность

# %%
jobs = ol.jobs_sources(S, tuned[S]) + ol.jobs_order(pair) + ol.jobs_sensitivity(pair, {o: tuned[o] for o in ("adam", "adamw") if o not in pair})
print("заданий:", len(jobs))
t0 = time.time()
res = ol.run_jobs(jobs, RUNS)
print(f"готово за {(time.time() - t0) / 60:.0f} мин; ошибок {int((~res['ok'].astype(bool)).sum())}")
for _, r in res[~res["ok"].astype(bool)].iterrows():
    print(r["tag"], r.get("error"))
res.to_csv(OUT / "stoch_runs.csv", index=False)
print(res[res["ok"].astype(bool)][["tag", "val_wape", "test_wape", "best_es", "unstable"]].round(4).to_string())
