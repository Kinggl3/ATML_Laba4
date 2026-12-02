"""Синтетические данные в формате датасета ВКР (папка lab + graph) — только для отладки кода ЛР4.

Цифры на синтетике ничего не говорят о метро; они проверяют, что код работает от начала до конца.
python tests/make_synthetic.py --out tests/synth  →  tests/synth/lab/*.parquet, tests/synth/graph/*.npy
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

GCOLS = ["is_holiday", "is_day_before_holiday", "is_day_after_holiday", "is_school_day", "xmas_week",
         "is_city_event", "holiday_shopping_weekend", "regime_student_omny", "cp_active", "doy_sin", "doy_cos"]
WEATHER = ["temperature_2m", "apparent_temperature", "relative_humidity_2m", "precipitation", "snowfall",
           "cloud_cover", "wind_speed_10m"]


def make(out: Path, n_st=24, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2023-01-01 00:00", "2026-09-24 23:00", freq="h")
    T = len(idx)
    days = idx.normalize()
    ud = days.unique()
    D = len(ud)
    dpos = pd.Series(np.arange(D), index=ud)[days].to_numpy()
    dow_d = ud.dayofweek.to_numpy()
    hol_d = np.zeros(D, bool)
    for yy in range(2023, 2027):
        for md in ["01-01", "05-26", "06-19", "07-04", "09-07", "11-27", "12-25"]:
            t = pd.Timestamp(f"{yy}-{md}")
            if t in ud:
                hol_d[ud.get_loc(t)] = True
    event_d = rng.random(D) < 0.03
    h = idx.hour.to_numpy()
    hh = np.arange(24)
    wkd = 0.2 + 2.6 * np.exp(-0.5 * ((hh - 8) / 1.2) ** 2) + 2.2 * np.exp(-0.5 * ((hh - 17.5) / 1.6) ** 2) + 0.9 * ((hh >= 6) & (hh <= 21))
    wke = 0.15 + 1.2 * np.exp(-0.5 * ((hh - 14) / 4.0) ** 2)
    off = (dow_d >= 5) | hol_d
    prof = np.where(off[:, None], wke[None], wkd[None])                     # (D, 24)
    # общегородской уровень дня: AR(1) + редкие провалы; праздники ниже
    z = np.zeros(D)
    for d in range(1, D):
        z[d] = 0.45 * z[d - 1] + rng.normal(0, 0.05)
    z += np.where(rng.random(D) < 0.01, -0.3, 0.0) + np.where(hol_d, -0.35, 0.0)
    rain_d = rng.random(D) < 0.08
    z += np.where(rain_d, -0.06, 0)
    scale = rng.lognormal(4.5, 1.0, n_st)
    commute = rng.uniform(-0.4, 0.4, n_st)
    venue = np.array([""] * n_st, dtype=object)
    venue[0], venue[1] = "Yankee Stadium", "Citi Field / USTA"
    lam = (prof[dpos, h] * np.exp(z[dpos]))[:, None] * scale[None, :] * (1 + commute[None, :] * np.where(h < 12, 1, -1)[:, None])
    # соседи: станция i получает часть вчерашнего отклонения станции i-1 (чтобы граф что-то значил)
    loc = np.exp(rng.normal(0, 0.08, (D, n_st)))
    loc = loc * np.roll(loc, 1, axis=1) ** 0.5
    lam = lam * loc[dpos]
    # события у площадок
    ev_rows = []
    for d in np.where(event_d)[0]:
        k = rng.integers(2)
        start = ud[d] + pd.Timedelta(hours=19)
        status = "postponed" if rng.random() < 0.05 else "final"
        ev_rows.append({"start": start, "kind": ["mlb_yankees", "mlb_mets"][k], "status": status})
        if status == "final":
            rows = np.where((dpos == d) & (h >= 17) & (h <= 23))[0]
            lam[rows, k] *= 4.0
    y = rng.poisson(np.clip(lam, 0, None)).astype("float32")
    closed = np.zeros((T, n_st), bool)
    for _ in range(40):                                                      # закрытия выходного дня
        d, s = rng.integers(60, D), rng.integers(n_st)
        rows = dpos == d
        closed[rows, s] = True
        y[rows, s] *= 0.02
    cols = [str(600 + i) for i in range(n_st)]
    lab = out / "lab"
    lab.mkdir(parents=True, exist_ok=True)
    (out / "graph").mkdir(exist_ok=True)
    pd.DataFrame(y, index=idx, columns=cols).to_parquet(lab / "ridership_wide.parquet")
    pd.DataFrame(closed, index=idx, columns=cols).to_parquet(lab / "closed_wide.parquet")
    doy = idx.dayofyear.to_numpy()
    cov = pd.DataFrame(index=idx)
    cov["hour"], cov["dow"] = h, idx.dayofweek
    cov["is_holiday"] = hol_d[dpos].astype(int)
    cov["is_day_before_holiday"] = np.roll(hol_d, -1)[dpos].astype(int)
    cov["is_day_after_holiday"] = np.roll(hol_d, 1)[dpos].astype(int)
    cov["is_school_day"] = ((dow_d < 5) & ~hol_d & ~ud.month.isin([7, 8]))[dpos].astype(int)
    cov["xmas_week"] = ((idx.month == 12) & (idx.day >= 24)).astype(int)
    cov["is_city_event"] = (rng.random(D) < 0.01)[dpos].astype(int)
    cov["holiday_shopping_weekend"] = 0
    cov["regime_student_omny"] = (idx >= "2024-09-05").astype(int)
    cov["cp_active"] = (idx >= "2025-01-05").astype(int)
    cov["doy_sin"], cov["doy_cos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    cov["is_dst_double_hour"] = 0
    temp = 12 - 12 * np.cos(2 * np.pi * (doy - 20) / 365.25) + rng.normal(0, 3, T)
    cov["temperature_2m"], cov["apparent_temperature"] = temp, temp - 1
    cov["relative_humidity_2m"] = rng.uniform(30, 90, T)
    cov["precipitation"] = np.where(rain_d[dpos], rng.gamma(1.0, 1.2, T), 0.0)
    cov["snowfall"] = np.where((temp < 0) & rain_d[dpos], 0.3, 0.0)
    cov["cloud_cover"], cov["wind_speed_10m"] = rng.uniform(0, 100, T), rng.gamma(2, 5, T)
    cov = cov.astype("float32")
    cov.to_parquet(lab / "covariates_time.parquet")
    fc = cov[WEATHER].copy()
    fc["temperature_2m"] += rng.normal(0, 1.3, T).astype("float32")
    fc["precipitation"] *= rng.uniform(0.3, 1.7, T).astype("float32")
    fc.loc[fc.index < "2024-03-01"] = np.nan
    fc.to_parquet(lab / "weather_forecast_city.parquet")
    lat, lon = rng.uniform(40.6, 40.9, n_st), rng.uniform(-74.0, -73.8, n_st)
    st = pd.DataFrame({"station_complex_id": cols, "scale_weekday": scale * wkd.sum(), "commute_index": commute,
                       "cluster": rng.integers(0, 4, n_st), "n_lines": rng.integers(1, 5, n_st),
                       "in_cbd": (rng.random(n_st) < 0.3).astype(int),
                       "borough": rng.choice(["M", "Bk", "Q", "Bx"], n_st), "venue": venue,
                       "od_out_flow": scale * 20, "od_in_flow": scale * 20, "od_out_degree": 10,
                       "latitude": lat, "longitude": lon})
    st["venue"] = st["venue"].replace("", None)
    st.to_parquet(lab / "station_static.parquet")
    pd.DataFrame(ev_rows).to_csv(lab / "events.csv", index=False)
    A = np.zeros((n_st, n_st), "float32")
    for i in range(n_st):
        A[i, (i - 1) % n_st] = A[i, (i + 1) % n_st] = 1
    np.save(out / "graph" / "adj_line.npy", A)
    dist = np.hypot(lat[:, None] - lat[None], lon[:, None] - lon[None])
    np.save(out / "graph" / "adj_dist.npy", (np.exp(-(dist / 0.05) ** 2) * (1 - np.eye(n_st))).astype("float32"))
    od = rng.gamma(1.0, 50, (n_st, n_st)).astype("float32")
    for i in range(n_st):
        od[(i - 1) % n_st, i] += 2000                                        # главный источник поездок — сосед
    np.save(out / "graph" / "adj_od.npy", od)
    np.save(out / "graph" / "adj_od_dyn_top10.npy", np.stack([np.stack([(od > np.quantile(od, 0.6)).astype("float32")] * 5)] * 2))
    return lab


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/synth")
    ap.add_argument("--stations", type=int, default=24)
    a = ap.parse_args()
    print("→", make(Path(a.out), a.stations))
