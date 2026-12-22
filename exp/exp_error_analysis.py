"""조건별 오류 분석.

대상: ablation 에서 저장한 test 예측 (기본: Random Forest · Set A = val 최고 모델 + 단순성 원칙)
비교: Baseline(lag_7), Ridge(같은 피처셋)

산출물 (results/tables, results/figures)
  error_breakdown.csv          조건별 MAE·RMSE·편향·표본 수·전체 오차 중 비중
                               (평일/주말·공휴일, 비우천/우천/강한 비, 급증일, 수집 공백 다음날, 자치구, 유형, 월, 요일)
  error_cross_district.csv     자치구 × 평일/휴일 × 우천/비우천 교차표
  error_by_station.csv         대여소별 성능 (최악 대여소 확인용)
  error_top10_cases.csv        절대오차 상위 10개 실패 사례 + 당시 날씨·특이사항 자동 기술 (+ 수동 비고 칸)
  error_top10_overpredictions.csv  과대예측 상위 10개 (우천일 실패 유형)
  error_top10_days.csv         날짜 단위 총 절대오차 상위 10일
  fig08_error_conditions.png / fig09_test_daily.png / fig12_relmae_heatmap.png  (utils/figures.py 스타일)

강수·기온 등 eval_* 는 대상일 실제값이며 사후 분해에만 사용한다 (모델 피처 아님).

사용법
  python -m exp.exp_error_analysis
  python -m exp.exp_error_analysis --model hgb --feature-set set_C
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from utils.config import FIGURE_DIR, HOLIDAY_FILE, HOLIDAY_SUBDIR, PROCESSED_DIR, RAW_DIR, TABLE_DIR
from model.models import MODEL_LABELS
from utils.tools import get_logger, rel_path, save_json

log = get_logger("error_analysis", "error_analysis.log")

SPIKE_RATIO, SPIKE_MIN = 2.0, 20
HEAVY_RAIN_MM = 10.0
WEEKDAY_KO = ["월", "화", "수", "목", "금", "토", "일"]


# =========================================================================== load
def load_predictions(processed_dir: Path, model: str, fset: str) -> pd.DataFrame:
    p = pd.read_parquet(processed_dir / "predictions_ablation.parquet")
    main_col = f"pred_{model}__{fset}"
    if main_col not in p:
        raise SystemExit(f"{main_col} 없음 → python -m exp.exp_main ablation 먼저 실행")
    ctx_cols = ["station_id", "date", "station_name", "lag_1", "lag_7", "rolling_mean_7", "rolling_mean_28",
                "precipitation_lag1", "is_offday_lag1", "month"]
    mt = pd.read_parquet(processed_dir / "model_table.parquet")
    ctx = mt[[c for c in ctx_cols if c in mt]]
    df = p.merge(ctx, on=["station_id", "date"], how="left", validate="one_to_one")
    df["y"] = df["rental_count"].astype(float)
    df["pred_main"] = df[main_col]
    ridge_col = f"pred_ridge__{fset}"
    df["pred_ridge"] = df[ridge_col] if ridge_col in df and model != "ridge" else np.nan
    for k in ("main", "ridge", "baseline"):
        df[f"ae_{k}"] = (df["y"] - df[f"pred_{k}"]).abs()
    df["ratio_to_rm28"] = df["y"] / df["rolling_mean_28"].replace(0, np.nan)
    df["is_spike"] = df["y"].ge(SPIKE_RATIO * df["rolling_mean_28"]) & df["y"].ge(SPIKE_MIN)
    df["after_gap"] = df["lag_1"].isna()
    df["weekday_ko"] = df["date"].dt.dayofweek.map(dict(enumerate(WEEKDAY_KO)))
    return df


def _compared(df: pd.DataFrame) -> list[str]:
    return ["baseline", "ridge", "main"] if df["pred_ridge"].notna().any() else ["baseline", "main"]


# =========================================================================== breakdown
def summarize(d: pd.DataFrame, total_ae_main: float, models: list[str]) -> dict:
    r = {"n": len(d), "n_days": int(d["date"].nunique()), "n_stations": int(d["station_id"].nunique()),
         "y_mean": d["y"].mean()}
    for k in models:
        err = d[f"pred_{k}"] - d["y"]
        r[f"mae_{k}"] = err.abs().mean()
        r[f"rmse_{k}"] = float(np.sqrt((err**2).mean()))
        r[f"bias_{k}"] = err.mean()
    r["rel_mae_main_pct"] = r["mae_main"] / r["y_mean"] * 100 if r["y_mean"] else np.nan
    r["improve_vs_baseline_pct"] = (r["mae_baseline"] - r["mae_main"]) / r["mae_baseline"] * 100
    r["row_share_pct"] = np.nan  # 아래에서 채움
    r["error_share_pct"] = d["ae_main"].sum() / total_ae_main * 100
    return r


def dimension_groups(df: pd.DataFrame) -> list[tuple[str, str, pd.Series]]:
    rain = df["eval_precipitation"]
    g: list[tuple[str, str, pd.Series]] = [("전체", "전체", pd.Series(True, index=df.index))]
    g += [("요일 구분", "평일", df["is_offday"].eq(0)), ("요일 구분", "주말·공휴일", df["is_offday"].eq(1))]
    g += [
        ("강수(당일)", "비우천 (<0.1mm)", df["eval_is_rain"].eq(0)),
        ("강수(당일)", "우천 전체 (≥0.1mm)", df["eval_is_rain"].eq(1)),
        ("강수(당일)", "약한 비 (0.1~10mm)", df["eval_is_rain"].eq(1) & rain.lt(HEAVY_RAIN_MM)),
        ("강수(당일)", f"강한 비 (≥{HEAVY_RAIN_MM:.0f}mm)", rain.ge(HEAVY_RAIN_MM)),
    ]
    g += [("급증일", f"급증 (≥28일 평균×{SPIKE_RATIO:.0f})", df["is_spike"]), ("급증일", "일반", ~df["is_spike"])]
    g += [("수집 공백", "전날 공백(lag_1 결측)", df["after_gap"]), ("수집 공백", "정상", ~df["after_gap"])]
    g += [("입지 유형", t, df["district_type"].eq(t)) for t in sorted(df["district_type"].unique())]
    g += [("자치구", d, df["district"].eq(d)) for d in sorted(df["district"].unique())]
    g += [("월", f"{m}월", df["date"].dt.month.eq(m)) for m in sorted(df["date"].dt.month.unique())]
    g += [("요일", w, df["weekday_ko"].eq(w)) for w in WEEKDAY_KO]
    return g


def breakdown(df: pd.DataFrame) -> pd.DataFrame:
    models = _compared(df)
    total = df["ae_main"].sum()
    rows = []
    for dim, grp, mask in dimension_groups(df):
        if mask.sum() == 0:
            continue
        r = {"dimension": dim, "group": grp, **summarize(df[mask], total, models)}
        r["row_share_pct"] = mask.mean() * 100
        rows.append(r)
    return pd.DataFrame(rows)


def cross_district(df: pd.DataFrame) -> pd.DataFrame:
    models = _compared(df)
    total = df["ae_main"].sum()
    d = df.assign(
        day_type=np.where(df["is_offday"].eq(1), "주말·공휴일", "평일"),
        rain=np.where(df["eval_is_rain"].eq(1), "우천", "비우천"),
    )
    rows = []
    for (dist, dt, rn), g in d.groupby(["district", "day_type", "rain"]):
        rows.append({"district": dist, "district_type": g["district_type"].iat[0], "day_type": dt, "rain": rn,
                     **summarize(g, total, models)})
    return pd.DataFrame(rows).drop(columns=["row_share_pct"])


def by_station(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["station_id", "station_name", "district"], dropna=False)
    s = g.agg(n=("y", "size"), y_mean=("y", "mean"), y_max=("y", "max"), mae_main=("ae_main", "mean"),
              mae_baseline=("ae_baseline", "mean"), bias_main=("pred_main", "mean")).reset_index()
    s["bias_main"] = s["bias_main"] - s["y_mean"]
    s["rel_mae_main_pct"] = s["mae_main"] / s["y_mean"].replace(0, np.nan) * 100
    s["improve_vs_baseline_pct"] = (s["mae_baseline"] - s["mae_main"]) / s["mae_baseline"].replace(0, np.nan) * 100
    return s.sort_values("mae_main", ascending=False)


# =========================================================================== failure cases
def _holiday_names(raw_dir: Path) -> dict[pd.Timestamp, str]:
    f = raw_dir / HOLIDAY_SUBDIR / HOLIDAY_FILE
    if not f.exists():
        return {}
    h = pd.read_csv(f, parse_dates=["date"], encoding="utf-8-sig")
    return h.groupby("date")["holiday_name"].agg(lambda s: "·".join(dict.fromkeys(s.astype(str)))).to_dict()


def _city_ratio(table_dir: Path) -> dict[pd.Timestamp, float]:
    f = table_dir / "bike_day_totals.csv"
    if not f.exists():
        return {}
    t = pd.read_csv(f, parse_dates=["date"], encoding="utf-8-sig")
    return t.set_index("date")["ratio_to_prev28_median"].to_dict()


def describe_case(r: pd.Series, holidays: dict, city: dict) -> str:
    notes = []
    p, prev_p = r.get("eval_precipitation"), r.get("precipitation_lag1")
    if pd.notna(p) and p >= HEAVY_RAIN_MM:
        notes.append(f"당일 강한 비 {p:.1f}mm")
    elif pd.notna(p) and p >= 0.1:
        notes.append(f"당일 비 {p:.1f}mm")
    elif pd.notna(prev_p) and prev_p >= 0.1:
        notes.append(f"전날 비 {prev_p:.1f}mm 후 갠 날")
    ratio = r.get("ratio_to_rm28")
    if pd.notna(ratio) and ratio >= SPIKE_RATIO:
        notes.append(f"평소(28일 평균 {r['rolling_mean_28']:.0f}건)의 {ratio:.1f}배 급증")
    elif pd.notna(ratio) and ratio <= 0.3:
        notes.append(f"평소의 {ratio:.0%}로 급감")
    if r["date"] in holidays:
        notes.append(f"공휴일({holidays[r['date']]})")
    elif r["is_weekend"] == 1:
        notes.append("주말")
    if r.get("is_offday_lag1") == 1 and r["is_offday"] == 0:
        notes.append("휴일 다음 평일")
    if r.get("after_gap"):
        notes.append("전날 수집 공백(lag_1 결측)")
    c = city.get(r["date"])
    if c is not None and pd.notna(c) and (c < 0.6 or c > 1.3):
        notes.append(f"서울 전체 대여도 평소의 {c:.0%}")
    return " / ".join(notes) or "-"


CASE_COLS = {
    "date": "날짜",
    "weekday_ko": "요일",
    "station_id": "대여소ID",
    "station_name": "대여소명",
    "district": "자치구",
    "district_type": "입지유형",
    "y": "실제",
    "pred_main": "예측(주모델)",
    "pred_ridge": "예측(Ridge)",
    "pred_baseline": "예측(Baseline)",
    "ae_main": "절대오차",
    "direction": "오차방향",
    "lag_1": "전날",
    "lag_7": "전주 같은 요일",
    "rolling_mean_28": "직전28일 평균",
    "eval_precipitation": "당일 강수(mm)",
    "eval_temperature": "당일 평균기온",
    "precipitation_lag1": "전날 강수(mm)",
    "notes": "특이사항(자동)",
}


def case_table(rows: pd.DataFrame, holidays: dict, city: dict) -> pd.DataFrame:
    t = rows.copy()
    t["direction"] = np.where(t["pred_main"] < t["y"], "과소예측", "과대예측")
    t["notes"] = [describe_case(r, holidays, city) for _, r in t.iterrows()]
    t = t[[c for c in CASE_COLS if c in t]].rename(columns=CASE_COLS)
    t.insert(0, "순위", range(1, len(t) + 1))
    t["날짜"] = t["날짜"].dt.strftime("%Y-%m-%d")
    t["비고(수동 확인: 행사·공사 등)"] = ""
    return t.round(1)


def top_days(df: pd.DataFrame, n: int, holidays: dict, city: dict) -> pd.DataFrame:
    d = df.groupby("date").agg(
        n_stations=("y", "size"), actual=("y", "sum"), pred_main=("pred_main", "sum"),
        pred_baseline=("pred_baseline", "sum"), total_ae=("ae_main", "sum"), mae_main=("ae_main", "mean"),
        precip=("eval_precipitation", "first"), temp=("eval_temperature", "first"),
        prev_precip=("precipitation_lag1", "first"), is_offday=("is_offday", "first"),
    ).sort_values("total_ae", ascending=False).head(n).reset_index()
    d["weekday"] = d["date"].dt.dayofweek.map(dict(enumerate(WEEKDAY_KO)))
    d["holiday"] = d["date"].map(holidays).fillna("")
    d["city_ratio"] = d["date"].map(city)
    d["error_share_pct"] = d["total_ae"] / df["ae_main"].sum() * 100
    d["date"] = d["date"].dt.strftime("%Y-%m-%d")
    return d.round(2)


# =========================================================================== main
def run(processed_dir: Path = PROCESSED_DIR, table_dir: Path = TABLE_DIR, fig_dir: Path = FIGURE_DIR,
        raw_dir: Path = RAW_DIR, model: str = "rf", fset: str = "set_A", figures: bool = True) -> dict:
    df = load_predictions(processed_dir, model, fset)
    main_label = f"{MODEL_LABELS.get(model, model)} ({fset.replace('set_', 'Set ')})"
    holidays, city = _holiday_names(raw_dir), _city_ratio(table_dir)

    bd = breakdown(df)
    cross = cross_district(df)
    st = by_station(df)
    top = case_table(df.nlargest(10, "ae_main"), holidays, city)
    over = case_table(df[df["pred_main"] > df["y"]].nlargest(10, "ae_main"), holidays, city)
    days = top_days(df, 10, holidays, city)

    table_dir.mkdir(parents=True, exist_ok=True)
    rnd = lambda d: d.round({c: 2 for c in d.select_dtypes("number").columns})
    rnd(bd).to_csv(table_dir / "error_breakdown.csv", index=False, encoding="utf-8-sig")
    rnd(cross).to_csv(table_dir / "error_cross_district.csv", index=False, encoding="utf-8-sig")
    rnd(st).to_csv(table_dir / "error_by_station.csv", index=False, encoding="utf-8-sig")
    top.to_csv(table_dir / "error_top10_cases.csv", index=False, encoding="utf-8-sig")
    over.to_csv(table_dir / "error_top10_overpredictions.csv", index=False, encoding="utf-8-sig")
    days.to_csv(table_dir / "error_top10_days.csv", index=False, encoding="utf-8-sig")
    if figures:
        from utils.figures import error_figures

        figs = error_figures(df, bd, cross, fig_dir)
    else:
        figs = []
    save_json({"main_model": main_label, "compared": _compared(df), "n_test_rows": len(df),
               "spike": f"실제 ≥ rolling_mean_28×{SPIKE_RATIO} 그리고 ≥{SPIKE_MIN}건",
               "heavy_rain_mm": HEAVY_RAIN_MM, "figures": [rel_path(f) for f in figs]},
              table_dir / "error_analysis_config.json")

    show = bd[bd["dimension"].isin(["전체", "요일 구분", "강수(당일)", "급증일", "입지 유형"])]
    cols = ["group", "n", "mae_baseline", "mae_main", "rel_mae_main_pct", "bias_main", "row_share_pct", "error_share_pct"]
    log.info(f"조건별 오류 ({main_label})\n{show[cols].round(2).to_string(index=False)}")
    log.info(f"실패 사례 Top 10\n{top[['순위', '날짜', '대여소명', '자치구', '실제', '예측(주모델)', '특이사항(자동)']].to_string(index=False)}")
    return {"breakdown": bd, "cross": cross, "stations": st, "top10": top, "over10": over, "days": days, "figures": figs}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="조건별 오류 분석 + 실패 사례 Top 10")
    p.add_argument("--model", default="rf", choices=["rf", "ridge", "hgb"])
    p.add_argument("--feature-set", default="set_A", choices=["set_A", "set_B", "set_C"])
    p.add_argument("--no-figures", action="store_true")
    a = p.parse_args(argv)
    run(model=a.model, fset=a.feature_set, figures=not a.no_figures)
    return 0


if __name__ == "__main__":
    sys.exit(main())
