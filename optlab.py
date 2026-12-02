"""
ЛР4. Сравнение оптимизаторов на графовой сети ВКР (gnn_od_in, в духе Graph WaveNet).

Сеть, данные, цель и функция потерь берутся из репозитория ВКР (vkr-transit, src/train_gnn.py) без изменений.
Здесь меняется только то, что относится к оптимизации: оптимизатор, скорость обучения, расписание шага,
порядок данных и seed. Один запуск описывается словарём cfg (см. DEFAULT), результат запуска:

  <out>/<tag>.json       сводка: параметры, качество, время, память, признаки нестабильности
  <out>/<tag>.curve.csv  кривые: потери на обучении, норма градиента, потери на неделях ранней остановки, WAPE на val
  <out>/<tag>.npz        суммы |ошибки| и факта по дням и по режимам (для бутстрепа и анализа режимов)
  <out>/<tag>.pt         веса лучшего чекпойнта (если save_model)

Запуск списка заданий по нескольким GPU: run_jobs(jobs, out). Внутри — отдельный процесс на каждую GPU
(python optlab.py --jobs ... --shard i/n), данные загружаются один раз на процесс.
"""

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

VKR_URL = "https://github.com/Kinggl3/vkr-transit"
VKR_COMMIT = "7b19feb0eef0bfbbd11e63ee02b32705c15dbf91"      # версия кода ВКР, на которой сделана ЛР4

OPTS = ["sgd", "momentum", "nesterov", "adagrad", "rmsprop", "adam", "adamw", "radam"]
TITLE = {"sgd": "SGD", "momentum": "SGD + Momentum", "nesterov": "Nesterov", "adagrad": "AdaGrad",
         "rmsprop": "RMSprop", "adam": "Adam", "adamw": "AdamW", "radam": "RAdam"}
FAMILY = {"sgd": "sgd", "momentum": "sgd", "nesterov": "sgd",
          "adagrad": "adaptive", "rmsprop": "adaptive", "adam": "adaptive", "adamw": "adaptive", "radam": "adaptive"}
# Сетка скорости обучения: 5 точек с шагом ~×3 вокруг значения по умолчанию для метода. Процедура одна для всех.
LR_GRID = {
    "sgd": [0.01, 0.03, 0.1, 0.3, 1.0],
    "momentum": [0.003, 0.01, 0.03, 0.1, 0.3],
    "nesterov": [0.003, 0.01, 0.03, 0.1, 0.3],
    "adagrad": [0.001, 0.003, 0.01, 0.03, 0.1],
    "rmsprop": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    "adam": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    "adamw": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    "radam": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
}
SEEDS = [1, 2, 3, 4, 5]
SEED_TUNE = 0
TARGET_WAPE = float(os.environ.get("LAB4_TARGET", 0.100))    # «шагов до цели»: WAPE на val не хуже 0,100 (эталон ВКР norm_level — 0,103)
CLIP = 5.0                   # обрезка нормы градиента, как в ВКР
HORIZONS = {"h1": (1, 1), "h2-3": (2, 3), "h4-6": (4, 6), "h7-12": (7, 12), "h13-24": (13, 24)}

DEFAULT = {
    "opt": "adamw", "lr": 1e-3, "wd": 1e-4, "momentum": 0.9,
    "steps": 3000, "batch": 8, "eval_every": 300, "log_every": 50,
    "sched": "cosine", "warmup": 0.05,          # линейный разогрев 5% шагов, затем косинус до нуля
    "patience": 0,                               # > 0 — ранняя остановка по числу оценок без улучшения (протокол ВКР)
    "order": "iid",                              # iid — случайные точки (как в ВКР); block — блоки по 10 суток; chrono
    "seed": 1, "seed_init": None, "seed_data": None, "seed_drop": None,
    "graphs": ["od_in"], "adaptive": False, "channels": 32, "hist": 192, "until": "train",
    "eval_splits": ["val", "test"], "full_eval": False, "save_model": False, "save_preds": None, "save_steps": [],
    "pred_stride": None,
}


def env_int(name, default):
    return int(os.environ.get(name, default))


def budget():
    """Бюджеты шагов. Переменные окружения — только для отладки на синтетике."""
    return {"steps": env_int("LAB4_STEPS", 3000), "steps_tune": env_int("LAB4_STEPS_TUNE", 1200),
            "eval_every": env_int("LAB4_EVAL_EVERY", 300), "channels": env_int("LAB4_CHANNELS", 32),
            "epochs_vkr": env_int("LAB4_EPOCHS_VKR", 40), "per_epoch_vkr": env_int("LAB4_PER_EPOCH_VKR", 2400)}


def next_lr(lr, up=True):
    """Соседняя точка сетки 1 – 3 – 10 вверх или вниз."""
    e = math.floor(math.log10(lr) + 1e-9)
    is3 = abs(lr / 10 ** e - 3) < 0.5
    v = lr * ((10 / 3) if is3 else 3) if up else lr / (3 if is3 else (10 / 3))
    return float(f"{v:.3g}")


def seeds():
    s = os.environ.get("LAB4_SEEDS")
    return [int(x) for x in s.split(",")] if s else list(SEEDS)


# ---------------------------------------------------------------------------
# Код ВКР
# ---------------------------------------------------------------------------
def clone_vkr(dst="/kaggle/working/vkr-transit", commit=VKR_COMMIT) -> str:
    """Клонирует репозиторий ВКР на зафиксированной версии и добавляет src в путь импорта."""
    dst = str(dst)
    if not os.path.exists(os.path.join(dst, "src", "train_gnn.py")):
        subprocess.run(["git", "clone", VKR_URL, dst], check=True)
        subprocess.run(["git", "-C", dst, "checkout", "-q", commit], check=True)
    os.environ["VKR_SRC"] = os.path.join(dst, "src")
    use_vkr()
    return dst


def use_vkr():
    src = os.environ.get("VKR_SRC")
    if not src:
        for c in ["/kaggle/working/vkr-transit/src", "vkr-transit/src", "../vkr-transit/src"]:
            if os.path.exists(os.path.join(c, "train_gnn.py")):
                src = os.path.abspath(c)
                break
    if not src:
        raise FileNotFoundError("Не найден код ВКР: вызовите optlab.clone_vkr() или задайте VKR_SRC")
    if src not in sys.path:
        sys.path.insert(0, src)
    os.environ["VKR_SRC"] = src


def find_lab():
    """Папка датасета ВКР (ridership_wide.parquet). На Kaggle — среди подключённых Inputs."""
    if os.environ.get("VKR_LAB"):
        return os.environ["VKR_LAB"]
    for root in ["/kaggle/input"]:
        for dp, dn, fn in os.walk(root, followlinks=True):
            if "ridership_wide.parquet" in fn:
                os.environ["VKR_LAB"] = dp
                return dp
    raise FileNotFoundError("Не найден ridership_wide.parquet: подключите датасет ВКР (Add Input)")


def find_file(name, roots=("/kaggle/input", "/kaggle/working", ".")):
    """Первый файл с таким именем среди подключённых выводов ноутбуков."""
    for root in roots:
        for dp, dn, fn in os.walk(root, followlinks=True):
            if name in fn:
                return Path(dp) / name
    return None


def find_all(pattern, roots=("/kaggle/input", "/kaggle/working", ".")):
    out = []
    for root in dict.fromkeys(os.path.realpath(r) for r in roots):
        if os.path.isdir(root):
            out += sorted(Path(root).rglob(pattern))
    return list(dict.fromkeys(p.resolve() for p in out))


def results_dir(name="results") -> Path:
    p = Path(os.environ.get("LAB4_OUT", "/kaggle/working" if os.path.isdir("/kaggle/working") else ".")) / name
    p.mkdir(parents=True, exist_ok=True)
    return p


class Ctx:
    """Данные и тензоры ВКР, загруженные один раз; кэш выборок для оценки."""

    def __init__(self, hist=192, device=None):
        import torch
        use_vkr()
        find_lab()
        import baselines as bl
        import config as cf
        import evaluate as ev
        import features as ft
        import forecasting as fc
        import train_gnn as tg
        self.torch, self.tg, self.fc, self.ft, self.bl, self.cf, self.ev = torch, tg, fc, ft, bl, cf, ev
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.hist = hist
        self.data = fc.Data()
        self.fb = ft.FeatureBuilder(self.data)
        self.tb = tg.Tensors(self.data, self.fb, hist)
        self.static = torch.tensor(self.tb.S, device=self.device)
        self._sup, self._cache = {}, {}
        self.H, self.EPS = fc.H, bl.EPS

    def supports(self, graphs):
        key = tuple(graphs)
        if key not in self._sup:
            self._sup[key] = self.tg.load_supports(self.fb, list(graphs), self.device)
        return self._sup[key]

    def train_origins(self, until="train", hist=None):
        """Точки обучения и точки ранней остановки (последние 8 недель периода, каждая 7-я) — как в train_gnn.fit."""
        d, tg = self.data, self.tg
        end = self.cf.PERIODS[until][1]
        start = max(int(d.pos[tg.TRAIN_START]), (hist or self.hist) + 1)
        origins = np.arange(start, int(d.pos[end]) - self.H + 2)
        es_start = int(d.pos[end.normalize() - pd.Timedelta(weeks=tg.ES_WEEKS) + pd.Timedelta(days=1)])
        return origins[origins + self.H - 1 < es_start], origins[origins >= es_start][::7]

    def split(self, name, stride):
        """Точки прогноза выборки, факт, маска, дни, режимы — считаются один раз."""
        key = (name, stride)
        if key not in self._cache:
            d = self.data
            o = d.origins(name, stride)
            y, m = d.targets(o)
            tidx = d.target_index(o)
            days = d.index[o].normalize()
            ud = days.unique()
            day_id = pd.Series(np.arange(len(ud)), index=ud)[days].to_numpy()
            sl = {k: v for k, v in self.ev.build_slices(d, tidx).items() if k.startswith(("день", "погода", "событие", "часы"))}
            self._cache[key] = {"origins": o, "y": y, "m": m, "tidx": tidx, "day_id": day_id, "n_days": len(ud),
                                "days": ud, "slices": sl}
        return self._cache[key]

    def to_counts(self, P, origins, factor=None):
        """Логарифм отклонения → входы (как predict_split в ВКР). P ограничен, чтобы разошедшийся запуск не дал inf."""
        tidx = self.data.target_index(origins)
        nm = self.fb.norm[tidx]
        P = np.clip(np.nan_to_num(P, nan=0.0, posinf=10.0, neginf=-10.0), -10, 10)
        p = (np.nan_to_num(nm) + self.EPS) * np.exp(P) * (1.0 if factor is None else factor[None, :, None]) - self.EPS
        p = np.where(np.isnan(nm), np.nan_to_num(self.tb.week[tidx]), p)
        return np.clip(np.nan_to_num(p), 0, None).astype("float32")


def with_y(ctx: Ctx, y_new: np.ndarray) -> Ctx:
    """Копия контекста с изменённым рядом входов (сценарии): норма, отклонения и тензоры пересчитаны."""
    d2 = copy.copy(ctx.data)
    d2.y = y_new.astype("float32")
    fb2 = copy.copy(ctx.fb)
    fb2.d = d2
    fb2.norm = nm = ctx.bl.weekly_norm(d2)
    fb2.r = np.where(d2.open & ~np.isnan(nm), np.log((d2.y + ctx.EPS) / (np.nan_to_num(nm) + ctx.EPS)), np.nan).astype("float32")
    c2 = copy.copy(ctx)
    c2.data, c2.fb = d2, fb2
    c2.tb = ctx.tg.Tensors(d2, fb2, ctx.hist)
    c2._cache = {}
    return c2


# ---------------------------------------------------------------------------
# Оптимизаторы, расписание шага, порядок данных
# ---------------------------------------------------------------------------
def make_optimizer(name, params, lr, wd=1e-4, momentum=0.9):
    """8 методов из torch.optim. Остальные гиперпараметры — по умолчанию PyTorch.
    weight_decay одинаковый: у AdamW он отделён от градиента, у остальных — L2-добавка к градиенту."""
    import torch
    o = torch.optim
    if name == "sgd":
        return o.SGD(params, lr=lr, weight_decay=wd)
    if name == "momentum":
        return o.SGD(params, lr=lr, momentum=momentum, weight_decay=wd)
    if name == "nesterov":
        return o.SGD(params, lr=lr, momentum=momentum, nesterov=True, weight_decay=wd)
    if name == "adagrad":
        return o.Adagrad(params, lr=lr, weight_decay=wd)
    if name == "rmsprop":
        return o.RMSprop(params, lr=lr, weight_decay=wd)
    if name == "adam":
        return o.Adam(params, lr=lr, weight_decay=wd)
    if name == "adamw":
        return o.AdamW(params, lr=lr, weight_decay=wd)
    if name == "radam":
        return o.RAdam(params, lr=lr, weight_decay=wd)
    raise ValueError(name)


def lr_factor(step, total, sched="cosine", warmup=0.05):
    """Множитель к скорости обучения на шаге step (с нуля)."""
    if sched == "const":
        return 1.0
    w = max(1, int(round(warmup * total)))
    if step < w:
        return (step + 1) / w
    return 0.5 * (1 + math.cos(math.pi * (step - w) / max(1, total - w)))


class Sampler:
    """Порядок точек прогноза в обучении.

    iid    — на каждый отрезок между оценками случайные точки без возвращения (как эпоха в ВКР);
    block  — случайные блоки по 240 подряд идущих часов (10 суток), внутри блока батчи идут по времени;
    chrono — один проход по обучающему периоду по порядку времени.
    """
    BLOCK = 240

    def __init__(self, tr, order, batch, per_seg, total_steps, seed):
        self.tr, self.order, self.batch, self.per_seg = tr, order, batch, per_seg
        self.rng = np.random.default_rng(seed)
        self.buf = np.empty(0, dtype=tr.dtype)
        if order == "chrono":
            n = total_steps * batch
            self.buf = tr[np.linspace(0, len(tr) - 1, n).astype(int)] if n <= len(tr) else np.resize(tr, n)

    def _refill(self):
        n = self.per_seg * self.batch
        if self.order == "iid":
            self.buf = self.rng.choice(self.tr, size=min(n, len(self.tr)), replace=False)
        elif self.order == "block":
            k = max(1, n // self.BLOCK)
            starts = self.rng.choice(max(1, len(self.tr) - self.BLOCK), size=k, replace=False)
            self.buf = np.concatenate([self.tr[s:s + self.BLOCK] for s in starts])
        else:
            raise RuntimeError("порядок chrono исчерпан")

    def next(self):
        if len(self.buf) < self.batch:
            self._refill()
        b, self.buf = self.buf[:self.batch], self.buf[self.batch:]
        return b


# ---------------------------------------------------------------------------
# Модель и оценка
# ---------------------------------------------------------------------------
def build_model(ctx: Ctx, cfg, seed_init):
    tg, tb = ctx.tg, ctx.tb
    fixed, dyn = ctx.supports(cfg["graphs"])
    ctx.torch.manual_seed(seed_init)
    model = tg.GWNet(len(ctx.data.stations), tb.c_in, tb.c_fut, tb.S.shape[1], len(fixed) + int(dyn is not None),
                     cfg["adaptive"], C=cfg["channels"], skip=2 * cfg["channels"]).to(ctx.device)
    assert model.receptive <= cfg["hist"], "история короче поля зрения сети"
    return model, fixed, dyn


def predict_log(ctx, model, origins, weather, fixed, dyn, bs, with_target=False):
    return ctx.tg.run_model(model, ctx.tb, origins, weather, ctx.static, fixed, dyn, ctx.device, bs, with_target)


def wloss(P, Y, W):
    with np.errstate(all="ignore"):
        v = float((W * (np.nan_to_num(P, nan=1e3, posinf=1e3, neginf=-1e3) - Y) ** 2).sum() / max(W.sum(), 1e-9))
    return v if np.isfinite(v) else float("inf")


def bias_factor(ctx, P, Y, W):
    """Поправка смещения по горизонтам на неделях ранней остановки — формула из train_gnn.fit."""
    P = np.clip(np.nan_to_num(P), -10, 10)
    yc = np.where(W > 0, W * np.exp(Y) - ctx.EPS, 0)
    pc = np.where(W > 0, np.clip(W * np.exp(P) - ctx.EPS, 0, None), 0)
    return np.clip(yc.sum((0, 2)) / np.maximum(pc.sum((0, 2)), 1e-9), 0.9, 1.1)


def metrics(ctx, p, sp):
    """Метрики на выборке sp (см. Ctx.split) и суммы по дням и режимам."""
    y, m = sp["y"], sp["m"]
    e = np.where(m, p - y, 0.0)
    ys = np.where(m, y, 0.0)
    ae = np.abs(e)
    out = {"wape": float(ae.sum() / ys.sum()), "bias": float(e.sum() / ys.sum()), "mae": float(ae.sum() / max(m.sum(), 1))}
    for k, (a, b) in HORIZONS.items():
        out[f"wape_{k}"] = float(ae[:, a - 1:b].sum() / ys[:, a - 1:b].sum())
    nd = sp["n_days"]
    arr = {"ae_day": np.bincount(sp["day_id"], ae.sum((1, 2)), nd), "y_day": np.bincount(sp["day_id"], ys.sum((1, 2)), nd),
           "e_day": np.bincount(sp["day_id"], e.sum((1, 2)), nd)}
    names, sae, sy = [], [], []
    for k, sm in sp["slices"].items():
        mm = np.broadcast_to(sm, m.shape)
        names.append(k)
        sae.append(float(ae[mm].sum()))
        sy.append(float(ys[mm].sum()))
    arr["slice_ae"], arr["slice_y"] = np.array(sae), np.array(sy)
    return out, arr, names


def eval_split(ctx, model, fixed, dyn, cfg, factor, split, bs):
    stride = cfg.get("pred_stride") or (1 if cfg["full_eval"] else ctx.fc.STRIDE_COMMON)
    sp = ctx.split(split, stride)
    P = predict_log(ctx, model, sp["origins"], "forecast", fixed, dyn, bs)
    p = ctx.to_counts(P, sp["origins"], factor)
    return (*metrics(ctx, p, sp), sp, p)


# ---------------------------------------------------------------------------
# Один запуск
# ---------------------------------------------------------------------------
def tag_of(cfg):
    return cfg.get("tag") or f"{cfg['opt']}__lr{cfg['lr']:g}__s{cfg['seed']}"


def train_run(cfg, ctx: Ctx, out: Path) -> dict:
    """Обучение с фиксированным числом шагов (или с ранней остановкой, если patience > 0) и оценка."""
    torch = ctx.torch
    nn = torch.nn
    cfg = {**DEFAULT, **cfg}
    tag = tag_of(cfg)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    dev, tb, tg = ctx.device, ctx.tb, ctx.tg
    s_init = cfg["seed"] if cfg["seed_init"] is None else cfg["seed_init"]
    s_data = cfg["seed"] if cfg["seed_data"] is None else cfg["seed_data"]
    s_drop = cfg["seed"] if cfg["seed_drop"] is None else cfg["seed_drop"]

    model, fixed, dyn = build_model(ctx, cfg, s_init)
    opt = make_optimizer(cfg["opt"], model.parameters(), cfg["lr"], cfg["wd"], cfg["momentum"])
    steps, bs, every = cfg["steps"], cfg["batch"], cfg["eval_every"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, steps, cfg["sched"], cfg["warmup"]))
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    tr, es = ctx.train_origins(cfg["until"], cfg["hist"])
    if os.environ.get("LAB4_MAX_ES"):
        es = es[:int(os.environ["LAB4_MAX_ES"])]
    sampler = Sampler(tr, cfg["order"], bs, every, steps, s_data)
    tr_eval = np.sort(np.random.default_rng(0).choice(tr, size=min(192, len(tr)), replace=False))
    ebs = 2 * bs
    spv = ctx.split("val", ctx.fc.STRIDE_COMMON)       # кривая WAPE — на общем подсете точек val

    def es_eval():
        P, Y, W = predict_log(ctx, model, es, "actual", fixed, dyn, ebs, True)
        return wloss(P, Y, W), wloss(np.zeros_like(P), Y, W), (P, Y, W)

    def val_wape():
        P = predict_log(ctx, model, spv["origins"], "forecast", fixed, dyn, ebs)
        p = ctx.to_counts(P, spv["origins"])
        return float(np.where(spv["m"], np.abs(p - spv["y"]), 0).sum() / np.where(spv["m"], spv["y"], 0).sum())

    def save_state(path, factor=None):
        torch.save({"state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "factor": None if factor is None else factor.tolist(), "cfg": cfg}, path)

    if 0 in cfg["save_steps"]:
        save_state(out / f"{tag}.step0.pt")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(s_drop)                      # с этого места случайность torch — только dropout
    es0, zero_es, _ = es_eval()
    rows = [{"step": 0, "es_loss": es0, "val_wape": val_wape()}]
    best, best_step, best_state, bad = es0, 0, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
    acc = {"loss": [], "gn": []}
    nonfinite, clipped, run_nonfinite, done = 0, 0, 0, 0
    gn_all = []
    t_train = 0.0
    t0 = time.perf_counter()
    open_seg = True                                # идёт отрезок обучения, время которого ещё не учтено
    model.train()
    for step in range(1, steps + 1):
        open_seg = True
        b = tb.batch(sampler.next(), "actual")
        sup = fixed + ([dyn[b["slice"].to(dev)]] if dyn is not None else [])
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            p = model(b["x"].to(dev), b["fut"].to(dev), ctx.static, sup)
        loss = tg.wmse(p.float(), b["y"].to(dev), b["w"].to(dev))
        opt.zero_grad(set_to_none=True)
        lv = loss.item()
        done = step
        if not math.isfinite(lv):
            nonfinite += 1
            run_nonfinite += 1
            if run_nonfinite >= 50:                # расходимость: дальше считать бессмысленно
                break
        else:
            run_nonfinite = 0
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = float(nn.utils.clip_grad_norm_(model.parameters(), CLIP))
            scaler.step(opt)                       # при нечисловом градиенте шаг пропускается
            scaler.update()
            if math.isfinite(gn):
                acc["loss"].append(lv)
                acc["gn"].append(gn)
                gn_all.append(gn)
                clipped += gn > CLIP
            else:
                nonfinite += 1
        sched.step()
        is_eval = step % every == 0 or step == steps
        if step % cfg["log_every"] == 0 and not is_eval:
            rows.append({"step": step, "train_loss": float(np.mean(acc["loss"])) if acc["loss"] else np.nan,
                         "grad_norm": float(np.mean(acc["gn"])) if acc["gn"] else np.nan,
                         "lr": opt.param_groups[0]["lr"]})
            acc = {"loss": [], "gn": []}
        if is_eval:
            t_train += time.perf_counter() - t0
            open_seg = False
            e, _, _ = es_eval()
            rows.append({"step": step, "train_loss": float(np.mean(acc["loss"])) if acc["loss"] else np.nan,
                         "grad_norm": float(np.mean(acc["gn"])) if acc["gn"] else np.nan,
                         "lr": opt.param_groups[0]["lr"], "es_loss": e, "val_wape": val_wape()})
            acc = {"loss": [], "gn": []}
            if e < best - 1e-5:
                best, best_step, bad = e, step, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            if step in cfg["save_steps"]:
                save_state(out / f"{tag}.step{step}.pt")
            if cfg["patience"] and bad >= cfg["patience"]:
                break
            model.train()
            t0 = time.perf_counter()
    if open_seg:
        t_train += time.perf_counter() - t0
    gpu_mb = torch.cuda.max_memory_allocated() / 2 ** 20 if dev.type == "cuda" else None

    curve = pd.DataFrame(rows)
    curve.insert(0, "tag", tag)
    curve.to_csv(out / f"{tag}.curve.csv", index=False)
    ev = curve.dropna(subset=["es_loss"])
    final_es = float(ev["es_loss"].iloc[-1])
    hit = ev[(ev["val_wape"] <= TARGET_WAPE) & (ev["step"] > 0)]
    last_train = float(curve["train_loss"].dropna().iloc[-1]) if curve["train_loss"].notna().any() else float("nan")

    model.load_state_dict(best_state)
    _, _, (P, Y, W) = es_eval()
    factor = bias_factor(ctx, P, Y, W)
    Pt, Yt, Wt = predict_log(ctx, model, tr_eval, "actual", fixed, dyn, ebs, True)
    res = {"tag": tag, "ok": True, "cfg": cfg, "opt": cfg["opt"], "lr": cfg["lr"], "seed": cfg["seed"],
           "steps_done": int(done), "best_step": int(best_step), "best_es": float(best), "final_es": final_es,
           "es0": float(es0), "zero_es": float(zero_es), "train_eval_loss": wloss(Pt, Yt, Wt), "last_train_loss": last_train,
           "final_val_wape": float(ev["val_wape"].iloc[-1]),
           "steps_to_target": int(hit["step"].iloc[0]) if len(hit) else None,
           "time_train_s": round(t_train, 1), "s_per_step": round(t_train / max(done, 1), 4),
           "gpu_mb": None if gpu_mb is None else round(gpu_mb), "n_params": int(sum(p.numel() for p in model.parameters())),
           "nonfinite_steps": int(nonfinite), "clipped_share": float(clipped / max(len(gn_all), 1)),
           "gn_median": float(np.median(gn_all)) if gn_all else None, "gn_p99": float(np.quantile(gn_all, 0.99)) if gn_all else None,
           "gn_max": float(np.max(gn_all)) if gn_all else None,
           "bias_factor_mean": float(factor.mean()), "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"}
    # Признаки нестабильности (зафиксированы в протоколе до запуска)
    flags = {"nonfinite": nonfinite > 0, "collapse": bool(final_es > 1.5 * best), "no_learning": bool(best >= zero_es)}
    res["flags"] = flags
    res["unstable"] = bool(any(flags.values()))
    arrays, slice_names = {}, None
    for split in cfg["eval_splits"]:
        m, arr, slice_names, sp, p = eval_split(ctx, model, fixed, dyn, cfg, factor, split, ebs)
        res[split] = m
        arrays.update({f"{split}_{k}": v for k, v in arr.items()})
        if cfg["save_preds"]:
            ctx.fc.save_preds(cfg["save_preds"], split, ctx.data, sp["origins"], p)
    if slice_names is not None:
        res["slice_names"] = slice_names
    np.savez_compressed(out / f"{tag}.npz", **arrays)
    if cfg["save_model"]:
        save_state(out / f"{tag}.pt", factor)
    (out / f"{tag}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return res


def load_model(ctx: Ctx, path):
    """Сеть и поправка смещения из сохранённого чекпойнта."""
    ck = ctx.torch.load(path, map_location=ctx.device, weights_only=False)
    cfg = {**DEFAULT, **ck["cfg"]}
    model, fixed, dyn = build_model(ctx, cfg, 0)
    model.load_state_dict(ck["state"])
    factor = None if ck.get("factor") is None else np.array(ck["factor"])
    return model, fixed, dyn, cfg, factor


# ---------------------------------------------------------------------------
# Запуск списка заданий
# ---------------------------------------------------------------------------
def run_one(cfg, ctx, out):
    tag = tag_of(cfg)
    path = Path(out) / f"{tag}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    t = time.time()
    try:
        res = train_run(cfg, ctx, out)
    except Exception as e:                                     # ошибка одного запуска не должна ронять остальные
        res = {"tag": tag, "ok": False, "cfg": {**DEFAULT, **cfg}, "opt": cfg.get("opt"), "lr": cfg.get("lr"),
               "seed": cfg.get("seed"), "error": repr(e), "trace": traceback.format_exc()}
        (Path(out) / f"{tag}.error.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    v = res.get("val", {}).get("wape")
    print(f"[{time.strftime('%H:%M:%S')}] {tag}: " + (f"val WAPE {v:.4f}, " if v else "") +
          f"ok={res['ok']}, {(time.time() - t) / 60:.1f} мин" + (" НЕСТАБИЛЬНО" if res.get("unstable") else ""), flush=True)
    return res


def run_jobs(jobs, out, workers=None) -> pd.DataFrame:
    """Выполняет задания: по процессу на GPU (workers=0 — в текущем процессе)."""
    import torch
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for j in jobs:
        j["tag"] = tag_of({**DEFAULT, **j})
    assert len({j["tag"] for j in jobs}) == len(jobs), "повторяющиеся теги заданий"
    todo = [j for j in jobs if not (out / f"{j['tag']}.json").exists()]
    n = torch.cuda.device_count() if workers is None else workers
    if todo and n >= 1:
        todo.sort(key=lambda j: -j.get("steps", DEFAULT["steps"]) * j.get("batch", DEFAULT["batch"]))
        jf = out / "_jobs.json"
        jf.write_text(json.dumps(todo, ensure_ascii=False), encoding="utf-8")
        procs = []
        for i in range(n):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i), PYTHONWARNINGS="ignore")
            procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__), "--jobs", str(jf), "--out", str(out),
                                           "--shard", f"{i}/{n}"], env=env))
        codes = [p.wait() for p in procs]
        if any(codes):
            print("ВНИМАНИЕ: процесс завершился с ошибкой, коды:", codes)
    elif todo:
        ctx = Ctx(hist=todo[0].get("hist", DEFAULT["hist"]))
        for j in todo:
            run_one(j, ctx, out)
    return collect(out, [j["tag"] for j in jobs])


def collect(out, tags=None) -> pd.DataFrame:
    """Сводки запусков из папки (или из нескольких папок) в одну таблицу."""
    rows, seen = [], set()
    ds = [out] if isinstance(out, (str, Path)) else out
    ds = list(dict.fromkeys(Path(d).resolve() for d in ds))       # одна папка может прийти несколько раз
    for d in ds:
        for f in sorted(Path(d).glob("*.json")):
            if f.name.startswith("_") or (f.name.endswith(".error.json") and f.with_name(f.name[:-11] + ".json").exists()):
                continue
            r = json.loads(f.read_text(encoding="utf-8"))
            if "tag" not in r or (tags is not None and r["tag"] not in tags) or r["tag"] in seen:
                continue
            seen.add(r["tag"])
            row = {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
            for s in ("val", "test"):
                for k, v in (r.get(s) or {}).items():
                    row[f"{s}_{k}"] = v
            for k, v in (r.get("flags") or {}).items():
                row[f"flag_{k}"] = v
            c = r.get("cfg", {})
            for k in ("wd", "batch", "steps", "order", "sched", "seed_init", "seed_data", "seed_drop", "graphs", "patience"):
                row[k] = c.get(k) if not isinstance(c.get(k), list) else "+".join(c.get(k))
            row["dir"] = str(Path(d))
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Списки заданий по этапам
# ---------------------------------------------------------------------------
def base_cfg(**kw):
    b = budget()
    return {"steps": b["steps"], "eval_every": b["eval_every"], "channels": b["channels"], **kw}


def jobs_tune(grid=None):
    """Подбор скорости обучения: 5 значений на метод, один seed, укороченный бюджет, оценка только на неделях
    ранней остановки (val и test не используются)."""
    b = budget()
    out = []
    for o in OPTS:
        for lr in (grid or LR_GRID)[o]:
            out.append(base_cfg(opt=o, lr=lr, seed=SEED_TUNE, steps=b["steps_tune"], eval_splits=[],
                                tag=f"tune__{o}__lr{lr:g}"))
    return out


def jobs_main(lrs: dict):
    """Основное сравнение: 8 методов × 5 seed, подобранная скорость обучения."""
    return [base_cfg(opt=o, lr=lrs[o], seed=s, save_model=True, tag=f"main__{o}__s{s}",
                     save_steps=[0, budget()["eval_every"], budget()["steps"] // 2, budget()["steps"]] if (o == "adamw" and s == seeds()[0]) else [])
            for o in OPTS for s in seeds()]


def jobs_sources(opt, lr):
    """Источники случайности по одному: меняется только инициализация / порядок данных / dropout;
    rep — полный повтор с теми же seed (недетерминированность GPU)."""
    s0 = seeds()[0]
    out = []
    for kind in ("init", "data", "drop"):
        for s in seeds()[1:]:
            kw = {"seed_init": s0, "seed_data": s0, "seed_drop": s0, f"seed_{kind}": s}
            out.append(base_cfg(opt=opt, lr=lr, seed=s0, tag=f"src__{kind}__s{s}", **kw))
    out += [base_cfg(opt=opt, lr=lr, seed=s0, tag=f"src__rep__r{r}") for r in (1, 2)]
    return out


def jobs_order(opts_lr: dict, n_seeds=3):
    """Порядок данных: блоки по времени и один проход по времени вместо случайных точек."""
    return [base_cfg(opt=o, lr=lr, seed=s, order=order, tag=f"order__{order}__{o}__s{s}")
            for o, lr in opts_lr.items() for order in ("block", "chrono") for s in seeds()[:n_seeds]]


def jobs_sensitivity(opts_lr: dict, wd_extra: dict, n_seeds=2):
    """Чувствительность к размеру батча (при том же числе примеров) и к weight decay."""
    b = budget()
    out = []
    for o, lr in opts_lr.items():
        for bs in (4, 16):
            k = 8 / bs
            out += [base_cfg(opt=o, lr=lr, seed=s, batch=bs, steps=int(b["steps"] * k), eval_every=int(b["eval_every"] * k),
                             log_every=max(1, int(50 * k)), tag=f"sens__batch{bs}__{o}__s{s}") for s in seeds()[:n_seeds]]
    for o, lr in {**opts_lr, **wd_extra}.items():
        for wd in (0.0, 1e-2):
            out += [base_cfg(opt=o, lr=lr, seed=s, wd=wd, tag=f"sens__wd{wd:g}__{o}__s{s}") for s in seeds()[:n_seeds]]
    return out


def vkr_protocol(**kw):
    """Обучение точно как в ВКР (train_gnn.py): до 40 эпох по 2400 точек, постоянный шаг, остановка после 5 эпох
    без улучшения."""
    b = budget()
    per = b["per_epoch_vkr"] // 8
    return {"steps": b["epochs_vkr"] * per, "eval_every": per, "sched": "const", "patience": 5, "channels": b["channels"],
            "full_eval": True, "eval_splits": ["val"], **kw}


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", default="0/1")
    a = ap.parse_args()
    i, n = map(int, a.shard.split("/"))
    todo = json.loads(Path(a.jobs).read_text(encoding="utf-8"))[i::n]
    if todo:
        ctx = Ctx(hist=todo[0].get("hist", DEFAULT["hist"]))
        print(f"процесс {i}: заданий {len(todo)}, устройство {ctx.device}", flush=True)
        for j in todo:
            run_one(j, ctx, a.out)
