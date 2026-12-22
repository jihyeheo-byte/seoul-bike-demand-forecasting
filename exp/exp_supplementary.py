"""보충 분석: 강한 단순 규칙, 날씨 효과, 자료 공개 시점, 강건성을 확인하는 표를 만든다.

  python -m exp.exp_supplementary

출력 (results/tables)
  naive_baselines.csv          단순 규칙별 val/test MAE·RMSE. 최근 4주 같은 요일 평균(7·14·21·28일 전 평균)이 가장 강하다
  final_vs_rules.csv           최종 모델(RF Set A)과 단순 규칙 3개의 차이, 날짜 단위 부트스트랩 95% CI (val·test)
  weather_rain_transition.csv  Set A → Set B 변화를 '어제 비 × 오늘 비' 네 칸으로 나눔 (predictions_ablation 재사용)
  weather_group_ablation.csv   RF Set A에 어제 날씨·미세먼지를 묶음별로 하나씩 더해 다시 학습 (val·test)
  oracle_forecast.csv          당일 실제 강수를 넣은 RF: 오늘 비를 정확히 알 때의 개선 폭 (운영 모델 아님, 예보 가치의 기준점)
  set_selection_val.csv        최종 입력 묶음 선택 근거: val 에서 RF Set B − Set A 의 날짜 단위 부트스트랩 95% CI
                               (CI 가 0 을 포함하면 차이를 우연과 구분할 수 없으므로 더 단순한 Set A 를 쓴다)
  publication_lag.csv          공개 API 지연(최근 2~3일 미집계)을 가정해 3일 전까지의 기록만 쓴 RF와 단순 규칙
  robustness_no_mangwon.csv    한강버스 망원 선착장(5515)을 빼고 다시 계산한 오류 분석 지표
  test_scope.csv               시험 기간 달력 일수·평가 일수·휴면 제외 행 수

규칙은 본 실험과 같다: val 은 train 으로 학습, test 는 train+val 로 학습, 단순 규칙의 통계도 같은 구간에서만 계산.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from utils.config import PROCESSED_DIR, TABLE_DIR
from exp.exp_main import day_block_bootstrap
from model.models import build_model
from data_provider.preprocess import rolling_min_periods
from utils.tools import get_logger

log = get_logger("supplementary", "supplementary.log")

RAIN = ["precipitation_lag1", "is_rain_lag1"]
TEMP = ["temperature_lag1", "temp_max_lag1", "temp_min_lag1"]
OTHER = ["windspeed_lag1", "humidity_lag1", "visibility_km_lag1"]
AQ = ["pm10_lag1", "pm25_lag1", "ozone_lag1"]
ORACLE_RAIN = ["eval_precipitation", "eval_is_rain"]
RAIN_MM = 0.1
PUB_LAG = 3  # 공개 API 는 최근 2~3일이 비어 있음 → 내일(t) 예측에 t-3 까지만 쓸 수 있다고 가정
MANGWON = "5515."
RULES = {"lag_7": "지난주 같은 요일 (기준선)", "rolling_mean_28": "최근 28일 평균", "weekday_mean_4w": "최근 4주 같은 요일 평균"}


def _err(y, p) -> dict[str, float]:
    e = np.asarray(y, float) - np.asarray(p, float)
    return {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e**2))), "bias": float(np.mean(-e)), "n": int(len(e))}


def _rf_params() -> dict:
    ab = pd.read_csv(TABLE_DIR / "ablation_results.csv")
    row = ab[(ab["model"] == "rf") & (ab["feature_set"] == "set_A") & (ab["split"] == "test")].iloc[0]
    return json.loads(row["params"])


def _fit_frame(df: pd.DataFrame, splits: list[str]) -> pd.DataFrame:
    """본 실험(experiments.select_and_evaluate)과 같은 행 순서: 구간별로 이어 붙임 → 같은 표본 추출·같은 결과."""
    return pd.concat([df[df["split"] == s] for s in splits], ignore_index=True)


def _rf(feats, cat, target, fit, ev, params) -> np.ndarray:
    m = build_model("rf", feats, cat, params).fit(fit[feats], fit[target])
    return np.clip(m.predict(ev[feats]), 0, None)


def calendar_features() -> pd.DataFrame:
    """panel_full 의 달력 격자에서 추가 시차 피처를 만든다 (모두 calendar 기준, 결측일은 건너뜀).

    weekday_mean_4w = mean(y[t-7], y[t-14], y[t-21], y[t-28])
    lag_3, rolling_mean_7_d3, rolling_mean_28_d3 = 공개 API 지연을 가정한 피처 (t-3 까지만 사용)
    """
    pf = pd.read_parquet(PROCESSED_DIR / "panel_full.parquet", columns=["station_id", "date", "rental_count"])
    wide = pf.pivot(index="date", columns="station_id", values="rental_count").asfreq("D")

    def roll(shift: int, w: int) -> pd.DataFrame:
        return wide.shift(shift).rolling(w, min_periods=rolling_min_periods(w)).mean()

    parts = {
        "weekday_mean_4w": pd.concat([wide.shift(k) for k in (7, 14, 21, 28)]).groupby(level=0).mean(),
        f"lag_{PUB_LAG}": wide.shift(PUB_LAG),
        f"rolling_mean_7_d{PUB_LAG}": roll(PUB_LAG, 7),
        f"rolling_mean_28_d{PUB_LAG}": roll(PUB_LAG, 28),
    }
    out = None
    for name, w in parts.items():
        s = w.stack(future_stack=True).rename(name).reset_index()
        out = s if out is None else out.merge(s, on=["date", "station_id"], how="outer")
    return out


def _rule_preds(ev: pd.DataFrame) -> dict[str, pd.Series]:
    fb = ev["baseline_pred"]  # 값이 없을 때는 기준선과 같은 대체값
    return {"lag_7": fb, "rolling_mean_28": ev["rolling_mean_28"].fillna(fb), "weekday_mean_4w": ev["weekday_mean_4w"].fillna(fb)}


def naive_baselines(df: pd.DataFrame, target: str) -> pd.DataFrame:
    rows = []
    for split, fit_splits in (("val", ["train"]), ("test", ["train", "val"])):
        hist = df[df["split"].isin(fit_splits)]
        ev = df[df["split"] == split]
        g = hist[target].mean()
        st = ev["station_id"].map(hist.groupby("station_id")[target].mean()).fillna(g)
        sw_map = hist.groupby(["station_id", "weekday"])[target].mean()
        sw = pd.Series(pd.MultiIndex.from_arrays([ev["station_id"], ev["weekday"]]).map(sw_map), index=ev.index).fillna(g)
        fb = ev["baseline_pred"]
        rp = _rule_preds(ev)
        rules = {
            "global_mean": ("전체 평균", np.full(len(ev), g)),
            "station_mean": ("대여소 평균", st),
            "station_weekday_mean": ("대여소×요일 평균", sw),
            "lag_1": ("어제 값", ev["lag_1"].fillna(fb)),
            "lag_7": (RULES["lag_7"], rp["lag_7"]),
            "rolling_mean_7": ("최근 7일 평균", ev["rolling_mean_7"].fillna(fb)),
            "rolling_mean_28": (RULES["rolling_mean_28"], rp["rolling_mean_28"]),
            "weekday_mean_4w": (RULES["weekday_mean_4w"], rp["weekday_mean_4w"]),
        }
        for key, (label, pred) in rules.items():
            rows.append({"split": split, "rule": key, "label": label, **_err(ev[target], pred)})
    return pd.DataFrame(rows)


def final_vs_rules(df, target, val_pred_rf_a: np.ndarray) -> pd.DataFrame:
    """delta = 최종 모델 MAE − 규칙 MAE (음수 = 모델이 덜 틀림)."""
    pr = pd.read_parquet(PROCESSED_DIR / "predictions_ablation.parquet")[["station_id", "date", "pred_rf__set_A"]]
    te = df[df["split"] == "test"].merge(pr, on=["station_id", "date"], how="left", validate="one_to_one")
    va = df[df["split"] == "val"]
    rows = []
    for split, ev, pm in (("val", va, val_pred_rf_a), ("test", te, te["pred_rf__set_A"].to_numpy(float))):
        y = ev[target].to_numpy(float)
        for rule, pred in _rule_preds(ev).items():
            b = day_block_bootstrap(ev["date"], y, pred.to_numpy(float), pm)
            rows.append({"split": split, "rule": rule, "label": RULES[rule], "mae_rule": _err(y, pred)["mae"],
                         "mae_model": _err(y, pm)["mae"], **b})
            log.info(f"{split} RF − {rule}: {b['delta_mae']:+.2f} [{b['delta_mae_ci_low']:+.2f}, {b['delta_mae_ci_high']:+.2f}]")
    return pd.DataFrame(rows)


def rain_transition(df: pd.DataFrame, target: str) -> pd.DataFrame:
    pr = pd.read_parquet(PROCESSED_DIR / "predictions_ablation.parquet")
    lag = df.loc[df["split"] == "test", ["station_id", "date", "precipitation_lag1"]]
    pr = pr.merge(lag, on=["station_id", "date"], how="left", validate="one_to_one")
    pr["yesterday"] = np.where(pr["precipitation_lag1"] >= RAIN_MM, "rain", "dry")
    pr["today"] = np.where(pr["eval_precipitation"] >= RAIN_MM, "rain", "dry")
    rows = []
    for model in ("rf", "ridge", "hgb"):
        for (yd, td), g in pr.groupby(["yesterday", "today"]):
            a, b = _err(g[target], g[f"pred_{model}__set_A"]), _err(g[target], g[f"pred_{model}__set_B"])
            rows.append({"model": model, "yesterday": yd, "today": td, "n_days": g["date"].nunique(), "n": len(g),
                         "mae_A": a["mae"], "mae_B": b["mae"], "delta_mae": b["mae"] - a["mae"],
                         "bias_A": a["bias"], "bias_B": b["bias"]})
    return pd.DataFrame(rows)


def weather_groups(df, fs, target, params) -> tuple[pd.DataFrame, np.ndarray]:
    """RF Set A 에 묶음별로 더해 다시 학습. 'A+aq' 는 날씨 없이 미세먼지만 더한 독립 비교.
    val 의 Set A 예측도 함께 돌려준다 (final_vs_rules 에서 재사용)."""
    A, cat = fs["set_A"], fs["categorical"]
    variants = {"A": A, "A+rain": A + RAIN, "A+temp": A + TEMP, "A+other": A + OTHER, "A+aq": A + AQ,
                "B": fs["set_B"]}
    rows, val_a = [], None
    for split, fit_splits in (("val", ["train"]), ("test", ["train", "val"])):
        fit, ev = _fit_frame(df, fit_splits), df[df["split"] == split]
        y = ev[target].to_numpy(float)
        yd = (ev["precipitation_lag1"] >= RAIN_MM).to_numpy()
        td = (ev["eval_precipitation"] >= RAIN_MM).to_numpy()
        groups = {"dry_dry": ~yd & ~td, "dry_rain": ~yd & td, "rain_dry": yd & ~td, "rain_rain": yd & td}
        preds = {}
        for name, feats in variants.items():
            p = _rf(feats, cat, target, fit, ev, params)
            preds[name] = p
            row = {"split": split, "variant": name, "n_features": len(feats), **_err(y, p)}
            for gname, mask in groups.items():
                row[f"mae_{gname}"] = _err(y[mask], p[mask])["mae"]
            if name != "A":
                b = day_block_bootstrap(ev["date"], y, preds["A"], p)
                row.update({"delta_vs_A": b["delta_mae"], "ci_low": b["delta_mae_ci_low"], "ci_high": b["delta_mae_ci_high"]})
            rows.append(row)
            log.info(f"{split} {name}: MAE {row['mae']:.3f}")
        if split == "val":
            val_a = preds["A"]
    return pd.DataFrame(rows), val_a


def set_selection_val(df, fs, target, params) -> pd.DataFrame:
    """train 으로 학습한 RF Set A·B 를 val 에서 비교 (test 는 보지 않음)."""
    fit, ev = _fit_frame(df, ["train"]), df[df["split"] == "val"]
    preds = {name: _rf(fs[name], fs["categorical"], target, fit, ev, params) for name in ("set_A", "set_B")}
    y = ev[target].to_numpy(float)
    res = day_block_bootstrap(ev["date"], y, preds["set_A"], preds["set_B"])
    res.update({"model": "rf", "split": "val", "from": "set_A", "to": "set_B",
                "mae_A": float(np.mean(np.abs(y - preds["set_A"]))), "mae_B": float(np.mean(np.abs(y - preds["set_B"])))})
    log.info(f"val RF B-A {res['delta_mae']:+.3f} [{res['delta_mae_ci_low']:+.3f}, {res['delta_mae_ci_high']:+.3f}]")
    return pd.DataFrame([res])


def oracle(df, fs, target, params) -> pd.DataFrame:
    A, cat = fs["set_A"], fs["categorical"]
    fit, ev = _fit_frame(df, ["train", "val"]), df[df["split"] == "test"]
    y = ev[target].to_numpy(float)
    rain = (ev["eval_precipitation"] >= RAIN_MM).to_numpy()
    heavy = (ev["eval_precipitation"] >= 10).to_numpy()
    off = ev["is_offday"].astype(bool).to_numpy()
    groups = {"rain": rain, "dry": ~rain, "heavy": heavy, "offday_rain": off & rain}
    rows, preds = [], {}
    for name, feats in (("set_A", A), ("set_A+same_day_rain", A + ORACLE_RAIN)):
        p = _rf(feats, cat, target, fit, ev, params)
        preds[name] = p
        row = {"variant": name, "n_features": len(feats), **_err(y, p)}
        for gname, mask in groups.items():
            row[f"mae_{gname}"] = _err(y[mask], p[mask])["mae"]
        rows.append(row)
    b = day_block_bootstrap(ev["date"], y, preds["set_A"], preds["set_A+same_day_rain"])
    rows[1].update({"delta_vs_A": b["delta_mae"], "ci_low": b["delta_mae_ci_low"], "ci_high": b["delta_mae_ci_high"]})
    return pd.DataFrame(rows)


def publication_lag(df, fs, target, params) -> pd.DataFrame:
    """공개 API 를 그대로 쓰면 최근 2~3일 기록이 없다. 어제·최근 평균 대신 3일 전까지의 값으로 바꿔 다시 학습."""
    A, cat = fs["set_A"], fs["categorical"]
    recent = ["lag_1", "rolling_mean_7", "rolling_mean_28"]
    delayed = [f for f in A if f not in recent] + [f"lag_{PUB_LAG}", f"rolling_mean_7_d{PUB_LAG}", f"rolling_mean_28_d{PUB_LAG}"]
    pr = pd.read_parquet(PROCESSED_DIR / "predictions_ablation.parquet")[["station_id", "date", "pred_rf__set_A"]]
    fit = _fit_frame(df, ["train", "val"])
    te = df[df["split"] == "test"].merge(pr, on=["station_id", "date"], how="left", validate="one_to_one")
    y = te[target].to_numpy(float)
    p_lag = _rf(delayed, cat, target, fit, te, params)
    fb = te["baseline_pred"]
    rows = [
        {"variant": "rf_set_A", "label": "최종 모델 (어제 기록까지 사용)", **_err(y, te["pred_rf__set_A"])},
        {"variant": f"rf_set_A_lag{PUB_LAG}", "label": f"최종 모델 ({PUB_LAG}일 전 기록까지만 사용)", **_err(y, p_lag)},
        {"variant": "weekday_mean_4w", "label": "최근 4주 같은 요일 평균 (지연 영향 없음)", **_err(y, te["weekday_mean_4w"].fillna(fb))},
        {"variant": f"rolling_mean_28_d{PUB_LAG}", "label": f"최근 28일 평균 ({PUB_LAG}일 전까지)",
         **_err(y, te[f"rolling_mean_28_d{PUB_LAG}"].fillna(fb))},
        {"variant": "lag_7", "label": RULES["lag_7"], **_err(y, fb)},
    ]
    b = day_block_bootstrap(te["date"], y, te["weekday_mean_4w"].fillna(fb).to_numpy(float), p_lag)
    rows[1].update({"delta_vs_weekday_mean_4w": b["delta_mae"], "ci_low": b["delta_mae_ci_low"], "ci_high": b["delta_mae_ci_high"]})
    return pd.DataFrame(rows)


def robustness_no_mangwon(df, target) -> pd.DataFrame:
    pr = pd.read_parquet(PROCESSED_DIR / "predictions_ablation.parquet")[["station_id", "date", "pred_rf__set_A"]]
    te = df[df["split"] == "test"].merge(pr, on=["station_id", "date"], how="left", validate="one_to_one")
    err = (te["pred_rf__set_A"] - te[target]).abs()
    rain, heavy = te["eval_precipitation"] >= RAIN_MM, te["eval_precipitation"] >= 10
    mw = te["station_name"].astype(str).str.startswith(MANGWON)
    rows = []
    for label, keep in (("전체", pd.Series(True, index=te.index)), ("망원 선착장 제외", ~mw)):
        e, r, h = err[keep], rain[keep], heavy[keep]
        by_st = e.groupby(te.loc[keep, "station_id"]).sum().sort_values(ascending=False)
        top = te.loc[keep].assign(err=e).nlargest(10, "err")["station_name"].astype(str)
        rows.append({"subset": label, "n": int(keep.sum()), "mae": float(e.mean()),
                     "rain_row_share_pct": float(r.mean() * 100), "rain_error_share_pct": float(e[r].sum() / e.sum() * 100),
                     "heavy_row_share_pct": float(h.mean() * 100), "heavy_error_share_pct": float(e[h].sum() / e.sum() * 100),
                     "top10pct_station_error_share_pct": float(by_st.head(round(len(by_st) * 0.1)).sum() / by_st.sum() * 100),
                     "top10_cases_stations": " / ".join(top)})
    return pd.DataFrame(rows)


def test_scope(df) -> pd.DataFrame:
    te = df[df["split"] == "test"]
    d0, d1 = te["date"].min(), te["date"].max()
    cal = pd.date_range(d0, d1)
    pf = pd.read_parquet(PROCESSED_DIR / "panel_full.parquet", columns=["date", "is_dormant"])
    dorm = int((pf["date"].between(d0, d1) & pf["is_dormant"].fillna(False).astype(bool)).sum())
    return pd.DataFrame([{"start": d0.date(), "end": d1.date(), "calendar_days": len(cal), "evaluated_days": te["date"].nunique(),
                          "missing_days": " ".join(str(d.date()) for d in sorted(set(cal) - set(te["date"]))),
                          "rows": len(te), "dormant_rows_excluded": dorm,
                          "dormant_share_pct": dorm / (len(te) + dorm) * 100}])


def main() -> int:
    df = pd.read_parquet(PROCESSED_DIR / "model_table.parquet")
    df = df.merge(calendar_features(), on=["date", "station_id"], how="left", validate="one_to_one")
    fs = json.loads((PROCESSED_DIR / "feature_sets.json").read_text(encoding="utf-8"))
    target, params = fs["target"], _rf_params()
    wg, val_a = weather_groups(df, fs, target, params)
    out: dict[str, pd.DataFrame] = {
        "naive_baselines": naive_baselines(df, target),
        "final_vs_rules": final_vs_rules(df, target, val_a),
        "weather_rain_transition": rain_transition(df, target),
        "weather_group_ablation": wg,
        "oracle_forecast": oracle(df, fs, target, params),
        "set_selection_val": set_selection_val(df, fs, target, params),
        "publication_lag": publication_lag(df, fs, target, params),
        "robustness_no_mangwon": robustness_no_mangwon(df, target),
        "test_scope": test_scope(df),
    }
    for name, tab in out.items():
        path: Path = TABLE_DIR / f"{name}.csv"
        tab.to_csv(path, index=False, encoding="utf-8-sig")
        log.info(f"저장: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
