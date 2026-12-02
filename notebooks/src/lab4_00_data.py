# %% [markdown]
# # ЛР4 · lab4_00 — данные, источники случайности, параметры сценариев
#
# Задание 2 (протокол: разд. 2–3, 9). **Accelerator:** нет (CPU). **Internet:** да (клонируется код ВКР).
# Время: ~10 мин. **Inputs:** датасет ВКР (`VKR_PM232_Pevin_MTA`).
#
# Ноутбук сохраняет модули ЛР4 (`optlab.py`, `optstoch.py`, `optstat.py`) — дальше они едут в выводе этого
# ноутбука; строит паспорт данных для задачи обучения сети, считает пересечение окон (аналог дубликатов),
# проверяет отсутствие утечки и оценивает параметры стохастических сценариев по обучающему периоду.
# **Output:** `data_passport.md`, `scenario_params.json`, `randomness_map.md`, рисунки.

# %%
import os, sys, json, time, subprocess
from pathlib import Path
WORK = Path(os.environ.get("LAB4_OUT", "/kaggle/working" if os.path.isdir("/kaggle/working") else "."))
sys.path.insert(0, str(WORK))
import numpy as np, pandas as pd
import optlab as ol, optstat as st, optstoch as sx
ol.clone_vkr(os.environ.get("VKR_DIR", "/kaggle/working/vkr-transit"))
print("код ВКР:", os.environ["VKR_SRC"], "| данные:", ol.find_lab())
OUT = ol.results_dir()
pd.set_option("display.width", 220, "display.max_columns", 40)
ctx = ol.Ctx()
d, fb, tb = ctx.data, ctx.fb, ctx.tb
L = []                                   # строки паспорта
say = lambda s="": (print(s), L.append(s))

# %% [markdown]
# ## 1. Источник, объём, разбиение

# %%
tr, es = ctx.train_origins("train")
SP = {s: d.split_bounds(s) for s in ("train", "val", "test")}
say("# ЛР4. Паспорт данных для сравнения оптимизаторов\n")
say("Данные — датасет ВКР (MTA Subway Hourly Ridership, data.ny.gov), подготовка описана в паспорте ВКР "
    "(`vkr-transit/reports/data_passport.md`). Здесь — то, что важно для обучения сети и для выводов об оптимизаторах.\n")
say("## 1. Объём и разбиение\n")
say(f"- станций: {len(d.stations)}; часов: {len(d.index):,}; период: {d.index[0]:%d.%m.%Y} – {d.index[-1]:%d.%m.%Y}; "
    f"входов всего: {np.nansum(d.y):,.0f}".replace(",", " "))
rows = []
for s, (a, b) in SP.items():
    rows.append({"часть": s, "с": f"{d.index[a]:%d.%m.%Y}", "по": f"{d.index[b]:%d.%m.%Y}", "часов": b - a + 1,
                 "точек прогноза": len(d.origins(s)), "из них в оценке ЛР4 (каждая 7-я)": len(d.origins(s, 7))})
t_split = pd.DataFrame(rows)
say(st.md_table(t_split))
say(f"\nТочки обучения сети: {len(tr):,} (с {d.index[tr[0]]:%d.%m.%Y}); недели ранней остановки — последние 8 недель train: "
    f"{len(es)} точек (каждая 7-я, с {d.index[es[0]]:%d.%m.%Y}). По ним подбирается скорость обучения и выбирается чекпойнт. "
    "Разбиение по времени, без перемешивания, совпадает с ВКР и зафиксировано до запусков.".replace(",", " "))

# %% [markdown]
# ## 2. Целевая переменная и масштабы (вместо «баланса классов»)

# %%
from scipy import stats as ss
a, b = SP["train"]
r = fb.r[int(d.pos[ctx.tg.TRAIN_START]):b + 1]
rv = r[~np.isnan(r)]
scale = d.static["scale_weekday"].to_numpy(float)
yt = d.y[a:b + 1]
say("\n## 2. Целевая переменная и масштабы\n")
say("Задача — регрессия, поэтому вместо баланса классов описаны распределение цели и состав режимов. "
    "Цель сети — лог-отклонение входов от нормы: log((y + 10) / (норма + 10)); вес примера в функции потерь — норма + 10.\n")
t_target = pd.DataFrame([{"среднее": rv.mean(), "ст. откл.": rv.std(), "асимметрия": ss.skew(rv[::50]), "эксцесс": ss.kurtosis(rv[::50]),
                          "доля |r| > 1": (np.abs(rv) > 1).mean(), "доля |r| > 3 (обрезается на входе)": (np.abs(rv) > 3).mean(),
                          "доля пропусков (закрыто / нет нормы)": np.isnan(r).mean()}])
say(st.md_table(t_target))
say(f"\n- нулевых часов во входах (train): {100 * (yt == 0).mean():.1f}%; закрытых станция-часов: {100 * d.closed[a:b + 1].mean():.2f}%")
q = np.nanquantile(scale, [0.05, 0.5, 0.95])
say(f"- масштаб станций (входов в будний день): 5% — {q[0]:,.0f}, медиана — {q[1]:,.0f}, 95% — {q[2]:,.0f}; "
    f"максимум / минимум = {np.nanmax(scale) / max(np.nanmin(scale), 1):,.0f} раз".replace(",", " "))
w = np.nan_to_num(fb.norm[a:b + 1]) + ctx.EPS
ws = np.sort(w.sum(0))[::-1]
say(f"- вес в функции потерь сосредоточен: 10% крупнейших станций дают {100 * ws[:max(1, len(ws) // 10)].sum() / ws.sum():.0f}% веса "
    "— градиент определяется крупными станциями, шум мелких станций в него почти не входит")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ax[0].hist(np.clip(rv[::20], -3, 3), bins=120, color="#1f77b4")
ax[0].set_yscale("log"); ax[0].set_title("Цель сети: лог-отклонение от нормы (train)")
ax[1].hist(np.log10(np.clip(scale, 1, None)), bins=40, color="#2ca02c")
ax[1].set_title("log10 масштаба станций (входов в будний день)")
fig.tight_layout(); fig.savefig(OUT / "fig_target.png", dpi=110); plt.close(fig)

# %% [markdown]
# ## 3. Режимы временного ряда по частям выборки

# %%
say("\n## 3. Режимы временного ряда (доля потока, %)\n")
reg = {}
for s in ("val", "test"):
    sp = ctx.split(s, 7)
    tot = np.where(sp["m"], sp["y"], 0).sum()
    reg[s] = {k: 100 * np.where(sp["m"] & np.broadcast_to(v, sp["m"].shape), sp["y"], 0).sum() / tot
              for k, v in sp["slices"].items() if k.startswith(("день", "погода", "событие"))}
o = tr[::49]
y_, m_ = d.targets(o)
sl = ctx.ev.build_slices(d, d.target_index(o))
tot = np.where(m_, y_, 0).sum()
reg["train"] = {k: 100 * np.where(m_ & np.broadcast_to(v, m_.shape), y_, 0).sum() / tot for k, v in sl.items() if k in reg["val"]}
t_reg = pd.DataFrame(reg)[["train", "val", "test"]].rename_axis("режим")
say(st.md_table(t_reg, fmt=".1f", index=True))
say("\nРедкие режимы (праздники, события у площадок, ливни) занимают единицы процентов потока: в мини-батче из 8 точек "
    "их может не быть вовсе — это источник шума градиента и причина смотреть рейтинг оптимизаторов по режимам отдельно.")

# %% [markdown]
# ## 4. Полнота окон истории (вместо «длины текста») и пересечение окон (вместо «дубликатов»)

# %%
say("\n## 4. Окна истории: полнота и пересечение\n")
M = tb.M
cs = np.vstack([np.zeros((1, M.shape[1])), np.cumsum(M, 0)])
o = tr[::7]
full = (cs[o] - cs[o - ctx.hist]) / ctx.hist
say(f"- длина входа фиксирована: {ctx.hist} ч истории × {len(d.stations)} станций; меняется только доля наблюдённых значений")
say(f"- средняя доля наблюдённых значений в окне: {100 * full.mean():.2f}%; окон станции с пропусками > 10%: {100 * (full < 0.9).mean():.2f}%; "
    f"полностью пустых окон станции: {100 * (full == 0).mean():.3f}%")
ov = sx.window_overlap(ctx)
(OUT / "window_overlap.json").write_text(json.dumps(ov, indent=1), encoding="utf-8")
dup_ts = int(d.index.duplicated().sum())
yy = d.y
same_cols = sum(int(np.array_equal(yy[:, i], yy[:, j])) for i in range(yy.shape[1]) for j in range(i + 1, min(i + 4, yy.shape[1])))
D24 = yy[:len(yy) // 24 * 24].reshape(-1, 24, yy.shape[1])
nz = D24.sum(1) > 0
rep_day = ((D24[1:] == D24[:-1]).all(1) & nz[1:]).mean()
rep_week = ((D24[7:] == D24[:-7]).all(1) & nz[7:]).mean()
say(f"- точных дубликатов: повторов меток времени — {dup_ts}; одинаковых рядов у соседних станций — {same_cols}; "
    f"суток станции, совпадающих со вчерашними, — {100 * rep_day:.3f}%, с теми же сутками неделю назад — {100 * rep_week:.3f}%")
say(f"- «почти дубликаты» — пересечение окон. Соседние точки прогноза делят {100 * ov['adjacent_origins_overlap']:.1f}% истории "
    f"и {100 * ov['adjacent_targets_overlap']:.1f}% целевых часов. В эпохе ВКР ({ov['per_epoch']} случайных точек из {ov['train_origins']:,}) "
    f"у {100 * ov['share_origins_with_overlapping_neighbor']:.0f}% точек есть другая точка с пересекающимся окном, среднее пересечение "
    f"с ближайшей — {100 * ov['mean_overlap_with_nearest']:.0f}%".replace(",", " "))
say("- вывод: примеры обучения сильно зависимы; число «независимых» примеров намного меньше числа точек. Удалять их нельзя "
    "(это и есть скользящий прогноз), но это учтено: оценка идёт на каждой 7-й точке, интервалы — бутстрепом по блокам дней, "
    "зависимость мини-батчей измеряется в задании 5")

# %% [markdown]
# ## 5. Сдвиг между частями, утечка, проблемы качества

# %%
say("\n## 5. Сдвиг между частями выборки\n")
rows = []
for s in ("train", "val", "test"):
    a_, b_ = SP[s]
    lo = max(a_, int(d.pos[ctx.tg.TRAIN_START]))
    rr = fb.r[lo:b_ + 1]
    rows.append({"часть": s, "среднее лог-отклонение": float(np.nanmean(rr)), "ст. откл.": float(np.nanstd(rr)),
                 "ст. откл. общегородского уровня часа": float(np.nanstd(np.nanmean(rr, 1)))})
a_ = int(es[0]); rr = fb.r[a_:SP["train"][1] + 1]
rows.insert(1, {"часть": "недели ранней остановки", "среднее лог-отклонение": float(np.nanmean(rr)), "ст. откл.": float(np.nanstd(rr)),
                "ст. откл. общегородского уровня часа": float(np.nanstd(np.nanmean(rr, 1)))})
say(st.md_table(pd.DataFrame(rows)))
leak = ctx.tg.leak_test(tb, type("A", (), {"graphs": ["od_in"], "adaptive": False, "weather": "forecast"})(), ctx.device)
say(f"\n- тест утечки сети (порча данных после точки прогноза не меняет прогноз): {'пройден' if leak else 'НЕ ПРОЙДЕН'}")
say("\n## 6. Проблемы качества и схема предобработки\n")
say("| проблема | решение (как в ВКР) |\n| --- | --- |\n"
    "| часы без входов не публикуются | заполнены нулём |\n"
    "| закрытия станций | только маска: исключены из функции потерь и из метрик; как признак не используются (утечка) |\n"
    "| разброс масштабов станций в сотни раз | цель — отклонение от нормы в логарифмах, вес — норма + 10 |\n"
    "| выбросы отклонений | вход сети обрезан до ±3; обрезка нормы градиента 5,0 |\n"
    "| структурные сдвиги (OMNY для школьников, плата за въезд) | признаки-флаги режимов |\n"
    "| погода в будущем неизвестна | обучение на факте, оценка на прогнозе на сутки |\n"
    "| зависимые примеры (пересечение окон) | разбиение по времени; оценка на каждой 7-й точке; бутстреп блоками дней |")
(OUT / "data_passport.md").write_text("\n".join(L), encoding="utf-8")

# %% [markdown]
# ## 6. Карта источников случайности

# %%
rmap = """# ЛР4. Карта источников случайности

| источник | где возникает | чем управляется в ЛР4 | как измеряется |
| --- | --- | --- | --- |
| инициализация весов | создание сети (свёртки, эмбеддинги станций) | `seed_init` | 5 запусков, меняется только `seed_init` (lab4_03) |
| состав и порядок мини-батчей | случайный выбор 8 точек прогноза на шаг | `seed_data` | 5 запусков, меняется только `seed_data`; шум градиента σ² и его зависимость от размера батча |
| порядок данных во времени | случайные точки / блоки по 10 суток / проход по времени | параметр `order` | обучение при трёх порядках; косинус между шумом соседних батчей (марковский шум) |
| dropout (p = 0,1) | свёртка по графу и «голова» сети | `seed_drop` | 5 запусков, меняется только `seed_drop`; дисперсия градиента на одном батче при разных масках |
| seed целиком | всё перечисленное сразу | `seed` = 1…5 | основное сравнение: 5 seed на метод |
| недетерминированность GPU | cuDNN, смешанная точность (float16) | не управляется | повтор запуска с теми же seed |
| режим временного ряда | будни, выходные, праздники, события, ливни; уровень дня по городу | данные | WAPE по режимам; сценарии OU и марковские режимы на val |
| конечность оценочной выборки | 91 день val | — | бутстреп по блокам дней (7 суток) |
| подбор скорости обучения | сетка из 5 значений, один seed | одинаковая процедура | кривые чувствительности; расширение сетки, если лучшее значение на краю |

Одинаковый `seed` у разных оптимизаторов означает одинаковую инициализацию и одинаковую последовательность
мини-батчей — поэтому методы сравниваются попарно внутри seed (ранги, парный бутстреп).
"""
(OUT / "randomness_map.md").write_text(rmap, encoding="utf-8")
print(rmap)

# %% [markdown]
# ## 7. Параметры сценариев (по обучающему периоду, до запуска моделей)

# %%
par = sx.calibrate(ctx)
(OUT / "scenario_params.json").write_text(json.dumps(par, indent=1), encoding="utf-8")
print(json.dumps(par, indent=1))
g = sx.daily_city_level(ctx, "train")
fig, ax = plt.subplots(1, 2, figsize=(13, 3.6))
ax[0].plot(g.index, g["z"], lw=0.6, color="#1f77b4")
ax[0].scatter(g.index[g["special"]], g["z"][g["special"]], s=8, color="#d62728", label="праздники и события")
ax[0].axhline(par["ms"]["threshold"], color="k", ls=":", lw=1)
ax[0].set_title("Уровень дня по городу: log(входы / норма), train"); ax[0].legend()
ax[1].bar(range(1, 8), par["acf_1_7"], color="#2ca02c"); ax[1].set_title("Автокорреляция уровня дня, сдвиг 1–7 суток")
fig.tight_layout(); fig.savefig(OUT / "fig_city_level.png", dpi=110); plt.close(fig)
for f in ("optlab.py", "optstoch.py", "optstat.py"):
    assert (WORK / f).exists(), f
print("готово:", sorted(p.name for p in OUT.iterdir()))
