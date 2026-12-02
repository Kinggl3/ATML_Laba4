# %% [markdown]
# # ЛР4 · lab4_03b — стохастический анализ, часть 2: шум градиента и сценарии
#
# Задание 5 (протокол: разд. 8–9). **Accelerator:** GPU T4 ×1. **Internet:** да. Время: ~3–4 ч.
# **Inputs:** датасет ВКР, выводы `lab4-00-data`, `lab4-02-main`.
#
# 4. Шум градиента в чекпойнтах AdamW: σ², сигнал/шум, размер батча, хвосты, зависимость соседних батчей, dropout.
# 5. Сценарии на val: процесс OU и марковские режимы уровня дня; все 40 моделей основного сравнения без переобучения.
#
# **Output:** `grad_noise.csv`, `scenarios.csv`, `fig_grad_noise.png`.

# %%
#HEAD
import optstoch as sx
sel = json.loads(Path(_find("selection.json"), "selection.json").read_text(encoding="utf-8"))
S, C = sel["selected"], sel["contrast"] or ("momentum" if ol.FAMILY[sel["selected"]] == "adaptive" else "adamw")

# %% [markdown]
# ## 4. Шум градиента

# %%
ctx = ol.Ctx()
main_dir = Path(_find("main__adamw__s%d.json" % ol.seeds()[0]))
cks = sorted(main_dir.glob("main__adamw__s%d.step*.pt" % ol.seeds()[0]), key=lambda p: int(p.stem.split("step")[-1]))
extra = [main_dir / f"main__{o}__s{ol.seeds()[0]}.pt" for o in dict.fromkeys([S, C, "momentum"]) if o != "adamw"]
K = int(os.environ.get("LAB4_NOISE_K", 48))
rows = []
for ck in cks + [p for p in extra if p.exists()]:
    t = time.time()
    rows += sx.grad_noise(ctx, ck, K=K)
    print(ck.name, f"{time.time() - t:.0f} с")
noise = pd.DataFrame(rows)
noise.to_csv(OUT / "grad_noise.csv", index=False)
st.fig_noise(noise[noise["ckpt"].str.contains("step")], OUT / "fig_grad_noise.png")
print(noise[noise["mode"].isin(["iid", "seq", "iid+dropout", "dropout_only"])].drop(columns=["ac", "chain"], errors="ignore").round(5).to_string())

# %% [markdown]
# ## 5. Сценарии: OU и марковские режимы уровня дня (val)

# %%
par = json.loads(Path(_find("scenario_params.json"), "scenario_params.json").read_text(encoding="utf-8"))
ckpts = {p.stem: p for p in sorted(main_dir.glob("main__*__s*.pt")) if ".step" not in p.name}
print("моделей:", len(ckpts))
t0 = time.time()
sc = sx.run_scenarios(ctx, ckpts, par, n_paths=int(os.environ.get("LAB4_PATHS", 2)))
sc.to_csv(OUT / "scenarios.csv", index=False)
tab = sc.groupby(["scenario", "opt"])["wape"].mean().unstack().reindex(["real"] + list(sx.SCENARIOS))[[o for o in ol.OPTS if o in set(sc["opt"])]]
print(tab.round(4).to_string(), f"\n{(time.time() - t0) / 60:.0f} мин")
