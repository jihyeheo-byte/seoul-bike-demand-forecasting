"""실험 실행기.

E1 (모델 비교): Baseline / Ridge / Random Forest / HistGradientBoosting 을 같은 피처셋·같은 평가 구간에서 비교.

평가 절차
  1. 하이퍼파라미터 후보마다 train 에 fit → val MAE 계산
  2. val MAE 가 가장 낮은 후보 선택
  3. 선택된 설정으로 train+val 에 다시 fit → test 에서 1회 평가 (test 는 선택에 쓰지 않음)
  4. 예측값 음수는 0 으로 클리핑, 지표는 MAE·RMSE·Baseline 대비 MAE 개선율(%)
  Baseline 은 학습이 없으므로 val·test 모두 preprocess 가 만든 baseline_pred 를 그대로 사용

E2~E4 (피처 그룹 ablation): Set A(기본) → Set B(+기상) → Set C(+대기질)를 모델마다 같은 절차로 학습하고,
  test ΔMAE 의 유의성을 날짜 단위 블록 부트스트랩 95% CI 로 판단. 우천일·주말·자치구별 분해 포함.

사용법
  python -m exp.exp_main e1                    # Set C, 4개 모델
  python -m exp.exp_main e1 --feature-set set_A --models ridge hgb
  python -m exp.exp_main ablation              # E2~E4
  python -m exp.exp_main e5                    # E5-1 권역별 성능 + E5-2 전이 실험

E5 (공간 일반화)
  5-1: 4개 자치구 통합 학습 → 자치구·입지 유형별 test 성능, 평일/주말·우천·급증일 분해
  5-2: 한 자치구(또는 한 유형) train+val 로만 학습 → 다른 자치구 test 에 적용한 전이 행렬
       위치 식별 피처(station_id·district·위경도) 포함/제외 두 변형으로 전이 손실의 원인 분리
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.config import PROCESSED_DIR, RANDOM_STATE, TABLE_DIR
from model.models import MODEL_LABELS, PARAM_GRIDS, build_model
from utils.tools import get_logger, save_json

log = get_logger("experiments", "experiments.log")

KEEP_FOR_ANALYSIS = [
    "station_id",
    "date",
    "district",
    "district_type",
    "split",
    "weekday",
    "is_weekend",
    "is_holiday",
    "is_offday",
    "eval_precipitation",
    "eval_is_rain",
    "eval_temperature",
]


def load_data(processed_dir: Path) -> tuple[pd.DataFrame, dict]:
    df = pd.read_parquet(processed_dir / "model_table.parquet")
    fs = json.loads((processed_dir / "feature_sets.json").read_text(encoding="utf-8"))
    return df, fs


def metrics(y: pd.Series | np.ndarray, pred: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    err = y - np.asarray(pred, dtype=float)
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err**2))), "n": int(len(y))}


def predict_clipped(model, X: pd.DataFrame) -> np.ndarray:
    return np.clip(model.predict(X), 0, None)


def select_and_evaluate(
    name: str,
    feats: list[str],
    cat: list[str],
    tr: pd.DataFrame,
    va: pd.DataFrame,
    te: pd.DataFrame,
    target: str,
    grid: list[dict[str, Any]],
) -> tuple[dict, list[dict], np.ndarray]:
    """grid 후보를 val 로 고르고, train+val 재학습 후 test 예측. (best, tuning_log, test_pred) 반환."""
    tuning = []
    best = None
    for params in grid:
        t0 = time.perf_counter()
        m = build_model(name, feats, cat, params).fit(tr[feats], tr[target])
        fit_sec = time.perf_counter() - t0
        res = metrics(va[target], predict_clipped(m, va[feats]))
        tuning.append({"model": name, "params": json.dumps(params), **res, "fit_sec": round(fit_sec, 1)})
        log.info(f"  {name} {params} → val MAE {res['mae']:.3f} RMSE {res['rmse']:.3f} ({fit_sec:.0f}s)")
        if best is None or res["mae"] < best["val"]["mae"]:
            best = {"params": params, "val": res}
    trva = pd.concat([tr, va], ignore_index=True)
    t0 = time.perf_counter()
    final = build_model(name, feats, cat, best["params"]).fit(trva[feats], trva[target])
    best["refit_sec"] = round(time.perf_counter() - t0, 1)
    pred = predict_clipped(final, te[feats])
    best["test"] = metrics(te[target], pred)
    return best, tuning, pred


def run_e1(
    processed_dir: Path = PROCESSED_DIR,
    table_dir: Path = TABLE_DIR,
    feature_set: str = "set_C",
    models: tuple[str, ...] = ("ridge", "rf", "hgb"),
    grids: dict[str, list[dict[str, Any]]] | None = None,
) -> pd.DataFrame:
    grids = grids or PARAM_GRIDS
    df, fs = load_data(processed_dir)
    target, feats = fs["target"], fs[feature_set]
    cat = [c for c in fs["categorical"] if c in feats]
    tr, va, te = (df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    log.info(f"E1 {feature_set}: 피처 {len(feats)}개, train {len(tr):,} / val {len(va):,} / test {len(te):,}")

    rows: list[dict] = []
    base = {sp: metrics(d[target], d["baseline_pred"]) for sp, d in (("val", va), ("test", te))}
    for sp in ("val", "test"):
        rows.append({"model": "baseline", "split": sp, **base[sp], "params": "lag_7 (+train 대여소×요일 평균 대체)"})
    preds = te[[c for c in KEEP_FOR_ANALYSIS if c in te] + [target, "baseline_pred"]].copy()
    preds = preds.rename(columns={"baseline_pred": "pred_baseline"})

    tuning_all: list[dict] = []
    for name in models:
        log.info(f"[{name}] 후보 {len(grids[name])}개 val 선택 → train+val 재학습 → test")
        best, tuning, pred = select_and_evaluate(name, feats, cat, tr, va, te, target, grids[name])
        tuning_all += tuning
        for sp in ("val", "test"):
            rows.append(
                {
                    "model": name,
                    "split": sp,
                    **best[sp],
                    "params": json.dumps(best["params"]),
                    "refit_sec": best["refit_sec"] if sp == "test" else None,
                }
            )
        preds[f"pred_{name}"] = pred

    res = pd.DataFrame(rows)
    res["mae_improve_vs_baseline_pct"] = [
        round((base[r.split]["mae"] - r.mae) / base[r.split]["mae"] * 100, 2) for r in res.itertuples()
    ]
    res["model_label"] = res["model"].map(MODEL_LABELS)
    res["feature_set"] = feature_set
    res = res[["feature_set", "split", "model", "model_label", "mae", "rmse", "mae_improve_vs_baseline_pct", "n", "params", "refit_sec"]]
    res[["mae", "rmse"]] = res[["mae", "rmse"]].round(3)

    table_dir.mkdir(parents=True, exist_ok=True)
    tag = f"e1_{feature_set}"
    res.to_csv(table_dir / f"{tag}_model_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(tuning_all).to_csv(table_dir / f"{tag}_tuning.csv", index=False, encoding="utf-8-sig")
    preds.to_parquet(processed_dir / f"predictions_{tag}.parquet", index=False)
    save_json(
        {
            "experiment": "E1 model comparison",
            "feature_set": feature_set,
            "features": feats,
            "selection": "val MAE 최소 → train+val 재학습 → test 1회 평가",
            "random_state": RANDOM_STATE,
            "param_grids": {m: grids[m] for m in models},
            "split_sizes": {"train": len(tr), "val": len(va), "test": len(te)},
            "env": _env_versions(),
        },
        table_dir / f"{tag}_config.json",
    )
    show = res[res["split"] == "test"][["model_label", "mae", "rmse", "mae_improve_vs_baseline_pct"]]
    log.info(f"E1 test 결과 ({feature_set})\n{show.to_string(index=False)}")
    return res


# =========================================================================== E2~E4 ablation
ABLATION_SETS = {"set_A": "E2: 기본(달력+메타+시차)", "set_B": "E3: +기상", "set_C": "E4: +대기질"}
ABLATION_STEPS = [
    ("set_A", "set_B", "기상 추가 (E3−E2)"),
    ("set_B", "set_C", "대기질 추가 (E4−E3)"),
    ("set_A", "set_C", "기상+대기질 (E4−E2)"),
]


def day_block_bootstrap(
    dates: pd.Series, y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, n_boot: int = 2000, seed: int = RANDOM_STATE
) -> dict[str, float]:
    """B − A 의 MAE·RMSE 차이를 '날짜' 단위 블록 부트스트랩으로 추정.

    같은 날의 대여소들은 날씨·요일을 공유해 오차가 상관되므로, 행 단위가 아니라 날짜를 복원추출한다.
    음수 = B 가 더 좋음. p 값은 부트스트랩 분포가 0 의 반대편에 놓인 비율의 2배 (양측).
    """
    ea, eb = np.abs(y - pred_a), np.abs(y - pred_b)
    d = (
        pd.DataFrame({"date": dates.to_numpy(), "ea": ea, "eb": eb, "sa": ea**2, "sb": eb**2})
        .groupby("date")
        .agg(ea=("ea", "sum"), eb=("eb", "sum"), sa=("sa", "sum"), sb=("sb", "sum"), n=("ea", "size"))
    )
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    n = d["n"].to_numpy()[idx].sum(1)
    d_mae = (d["eb"].to_numpy()[idx].sum(1) - d["ea"].to_numpy()[idx].sum(1)) / n
    d_rmse = np.sqrt(d["sb"].to_numpy()[idx].sum(1) / n) - np.sqrt(d["sa"].to_numpy()[idx].sum(1) / n)
    tot = d.sum()
    mae_a = tot["ea"] / tot["n"]
    point = (tot["eb"] - tot["ea"]) / tot["n"]
    return {
        "delta_mae": float(point),
        "delta_mae_pct": float(point / mae_a * 100),
        "delta_mae_ci_low": float(np.percentile(d_mae, 2.5)),
        "delta_mae_ci_high": float(np.percentile(d_mae, 97.5)),
        "p_value": float(min(1.0, 2 * min((d_mae >= 0).mean(), (d_mae <= 0).mean()))),
        "delta_rmse": float(np.sqrt(tot["sb"] / tot["n"]) - np.sqrt(tot["sa"] / tot["n"])),
        "delta_rmse_ci_low": float(np.percentile(d_rmse, 2.5)),
        "delta_rmse_ci_high": float(np.percentile(d_rmse, 97.5)),
        "days_improved_pct": float(((d["eb"] / d["n"]) < (d["ea"] / d["n"])).mean() * 100),
        "n_days": int(len(d)),
    }


def condition_groups(te: pd.DataFrame) -> dict[str, pd.Series]:
    """오류 분해용 조건. 강수는 대상일 실제값(eval_*) — 사후 분석 전용."""
    g = {"전체": pd.Series(True, index=te.index)}
    if "eval_is_rain" in te and te["eval_is_rain"].notna().any():
        g["비우천일"] = te["eval_is_rain"].eq(0)
        g["우천일(≥0.1mm)"] = te["eval_is_rain"].eq(1)
        g["강한 비(≥10mm)"] = te["eval_precipitation"].ge(10)
    g["평일"] = te["is_offday"].eq(0)
    g["주말·공휴일"] = te["is_offday"].eq(1)
    for dist in sorted(te["district"].dropna().unique()):
        g[dist] = te["district"].eq(dist)
    return g


def run_ablation(
    processed_dir: Path = PROCESSED_DIR,
    table_dir: Path = TABLE_DIR,
    models: tuple[str, ...] = ("ridge", "rf", "hgb"),
    grids: dict[str, list[dict[str, Any]]] | None = None,
    n_boot: int = 2000,
) -> dict[str, pd.DataFrame]:
    grids = grids or PARAM_GRIDS
    df, fs = load_data(processed_dir)
    target = fs["target"]
    tr, va, te = (df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    y_te = te[target].to_numpy(dtype=float)
    preds = te[[c for c in KEEP_FOR_ANALYSIS if c in te] + [target, "baseline_pred"]].copy()
    preds = preds.rename(columns={"baseline_pred": "pred_baseline"})

    rows, tuning_all = [], []
    for fset, label in ABLATION_SETS.items():
        feats = fs[fset]
        cat = [c for c in fs["categorical"] if c in feats]
        log.info(f"=== {label} ({fset}, 피처 {len(feats)}개)")
        for name in models:
            best, tuning, pred = select_and_evaluate(name, feats, cat, tr, va, te, target, grids[name])
            tuning_all += [{**t, "feature_set": fset} for t in tuning]
            preds[f"pred_{name}__{fset}"] = pred
            for sp in ("val", "test"):
                rows.append(
                    {"experiment": label, "feature_set": fset, "n_features": len(feats), "model": name,
                     "split": sp, **best[sp], "params": json.dumps(best["params"])}
                )
    res = pd.DataFrame(rows)
    base = {sp: metrics(d[target], d["baseline_pred"]) for sp, d in (("val", va), ("test", te))}
    res["mae_improve_vs_baseline_pct"] = [
        round((base[r.split]["mae"] - r.mae) / base[r.split]["mae"] * 100, 2) for r in res.itertuples()
    ]

    sig_rows = []
    for name in models:
        for a, b, step in ABLATION_STEPS:
            r = day_block_bootstrap(te["date"], y_te, preds[f"pred_{name}__{a}"].to_numpy(), preds[f"pred_{name}__{b}"].to_numpy(), n_boot)
            sig_rows.append({"model": name, "comparison": step, "from": a, "to": b, **r})
    sig = pd.DataFrame(sig_rows)
    sig["significant_5pct"] = (sig["delta_mae_ci_high"] < 0) | (sig["delta_mae_ci_low"] > 0)

    cond_rows = []
    for cname, mask in condition_groups(te).items():
        if mask.sum() == 0:
            continue
        for name in models:
            r = {"condition": cname, "model": name, "n": int(mask.sum()), "n_days": int(te.loc[mask, "date"].nunique())}
            r["mae_baseline"] = float(np.abs(y_te[mask] - preds.loc[mask, "pred_baseline"]).mean())
            for fset in ABLATION_SETS:
                r[f"mae_{fset}"] = float(np.abs(y_te[mask] - preds.loc[mask, f"pred_{name}__{fset}"]).mean())
            r["delta_B_minus_A"] = r["mae_set_B"] - r["mae_set_A"]
            r["delta_C_minus_B"] = r["mae_set_C"] - r["mae_set_B"]
            cond_rows.append(r)
    cond = pd.DataFrame(cond_rows)

    table_dir.mkdir(parents=True, exist_ok=True)
    num = lambda d: d.round({c: 4 for c in d.select_dtypes("number").columns if c not in ("n", "n_days", "n_features")})
    num(res).to_csv(table_dir / "ablation_results.csv", index=False, encoding="utf-8-sig")
    num(sig).to_csv(table_dir / "ablation_significance.csv", index=False, encoding="utf-8-sig")
    num(cond).to_csv(table_dir / "ablation_by_condition.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(tuning_all).to_csv(table_dir / "ablation_tuning.csv", index=False, encoding="utf-8-sig")
    preds.to_parquet(processed_dir / "predictions_ablation.parquet", index=False)
    save_json(
        {
            "experiment": "E2~E4 feature-group ablation",
            "sets": {k: {"label": v, "features": fs[k]} for k, v in ABLATION_SETS.items()},
            "selection": "모델·세트별로 val MAE 최소 후보 → train+val 재학습 → test 1회 평가",
            "significance": f"test 날짜 단위 블록 부트스트랩 {n_boot}회, 95% 백분위 CI, 양측 p",
            "random_state": RANDOM_STATE,
            "param_grids": {m: grids[m] for m in models},
            "env": _env_versions(),
        },
        table_dir / "ablation_config.json",
    )
    show = res[res["split"] == "test"].pivot(index="model", columns="feature_set", values="mae").round(3)
    log.info(f"Ablation test MAE\n{show.to_string()}")
    log.info(
        "유의성 (ΔMAE = to − from, 음수면 개선)\n"
        + sig[["model", "comparison", "delta_mae", "delta_mae_ci_low", "delta_mae_ci_high", "p_value", "days_improved_pct"]]
        .round(3)
        .to_string(index=False)
    )
    return {"results": res, "significance": sig, "by_condition": cond}


# =========================================================================== E5 spatial generalization
# E1·ablation 에서 val 로 선택된 설정을 고정 사용 (자치구별 재튜닝 없음 → 비교 조건 통일)
E5_PARAMS: dict[str, dict[str, Any]] = {"ridge": {"alpha": 10.0}, "rf": PARAM_GRIDS["rf"][0], "hgb": PARAM_GRIDS["hgb"][0]}
ID_FEATURES = ["station_id", "district", "lat", "lon", "rack_count"]
SPIKE_RATIO, SPIKE_MIN = 2.0, 20  # 급증일: 실제 ≥ 직전 28일 평균 × 2 이고 20건 이상


def _summary(y: np.ndarray, pred: np.ndarray, base: np.ndarray | None = None) -> dict[str, float]:
    m = metrics(y, pred)
    y_mean, p_mean = float(np.mean(y)), float(np.mean(pred))
    m.update(
        {
            "y_mean": y_mean,
            "pred_mean": p_mean,
            "bias": p_mean - y_mean,
            "scale_ratio": p_mean / y_mean if y_mean else np.nan,
            "rel_mae_pct": m["mae"] / y_mean * 100 if y_mean else np.nan,
        }
    )
    if base is not None:
        b = float(np.mean(np.abs(y - base)))
        m["mae_baseline"] = b
        m["improve_vs_baseline_pct"] = (b - m["mae"]) / b * 100 if b else np.nan
    return m


def e5_conditions(te: pd.DataFrame) -> dict[str, pd.Series]:
    g = {"전체": pd.Series(True, index=te.index), "평일": te["is_offday"].eq(0), "주말·공휴일": te["is_offday"].eq(1)}
    if "eval_is_rain" in te and te["eval_is_rain"].notna().any():
        g["비우천일"] = te["eval_is_rain"].eq(0)
        g["우천일"] = te["eval_is_rain"].eq(1)
    g["급증일"] = te["rental_count"].ge(SPIKE_RATIO * te["rolling_mean_28"]) & te["rental_count"].ge(SPIKE_MIN)
    return g


def run_e5(
    processed_dir: Path = PROCESSED_DIR,
    table_dir: Path = TABLE_DIR,
    feature_set: str = "set_A",
    models: tuple[str, ...] = ("rf", "ridge"),
    params: dict[str, dict[str, Any]] | None = None,
    primary_pair: tuple[str, str] = ("영등포구", "마포구"),
) -> dict[str, pd.DataFrame]:
    """5-1 통합 모델의 자치구·유형별 성능 / 5-2 자치구·유형 간 전이 행렬."""
    params = params or E5_PARAMS
    df, fs = load_data(processed_dir)
    target = fs["target"]
    feats = fs[feature_set]
    tr, va, te = (df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test"))
    trva = pd.concat([tr, va], ignore_index=True)
    y_te, base_te = te[target].to_numpy(dtype=float), te["baseline_pred"].to_numpy(dtype=float)
    keep = [c for c in KEEP_FOR_ANALYSIS if c in te] + [target, "baseline_pred", "rolling_mean_28"]
    preds = te[keep].rename(columns={"baseline_pred": "pred_baseline"}).copy()

    # ---------------------------------------------------------------- 5-1 통합 모델
    cat = [c for c in fs["categorical"] if c in feats]
    for m in models:
        log.info(f"[E5-1] 통합 {m} ({feature_set}) train+val 학습")
        mdl = build_model(m, feats, cat, params[m]).fit(trva[feats], trva[target])
        preds[f"pooled_{m}"] = predict_clipped(mdl, te[feats])

    by_unit, by_cond = [], []
    units = {"전체": pd.Series(True, index=te.index)}
    units |= {f"유형:{t}": te["district_type"].eq(t) for t in sorted(te["district_type"].unique())}
    units |= {d: te["district"].eq(d) for d in sorted(te["district"].unique())}
    conds = e5_conditions(te)
    for uname, umask in units.items():
        for m in ["baseline", *models]:
            col = "pred_baseline" if m == "baseline" else f"pooled_{m}"
            p = preds[col].to_numpy()
            by_unit.append({"unit": uname, "model": m, **_summary(y_te[umask], p[umask], base_te[umask])})
            for cname, cmask in conds.items():
                mk = (umask & cmask).to_numpy()
                if mk.sum():
                    by_cond.append(
                        {"unit": uname, "condition": cname, "model": m, "n_days": int(te.loc[mk, "date"].nunique()),
                         **_summary(y_te[mk], p[mk], base_te[mk])}
                    )
    pooled = pd.DataFrame(by_unit)
    pooled_cond = pd.DataFrame(by_cond)

    # ---------------------------------------------------------------- 5-2 전이
    variants = {"with_id": feats, "no_id": [f for f in feats if f not in ID_FEATURES]}
    levels = {"district": "district", "type": "district_type"}
    trans_rows = []
    for variant, vfeats in variants.items():
        vcat = [c for c in fs["categorical"] if c in vfeats]
        for level, col in levels.items():
            groups = sorted(te[col].unique())
            for m in models:
                for src in groups:
                    src_tr = trva[trva[col] == src]
                    mdl = build_model(m, vfeats, vcat, params[m]).fit(src_tr[vfeats], src_tr[target])
                    for tgt in groups:
                        mk = te[col].eq(tgt).to_numpy()
                        p = predict_clipped(mdl, te.loc[mk, vfeats])
                        trans_rows.append(
                            {"variant": variant, "level": level, "model": m, "source": src, "target": tgt,
                             "in_domain": src == tgt, "n_train": len(src_tr), **_summary(y_te[mk], p, base_te[mk])}
                        )
                        if variant == "with_id" and (src, tgt) == primary_pair:
                            preds.loc[mk, f"transfer_{m}_{src}_to_{tgt}"] = p
                log.info(f"[E5-2] {variant}/{level}/{m} 전이 {len(groups)}×{len(groups)} 완료")
    trans = pd.DataFrame(trans_rows)
    ind = trans[trans["in_domain"]].set_index(["variant", "level", "model", "target"])["mae"]
    trans["mae_in_domain"] = [ind[(r.variant, r.level, r.model, r.target)] for r in trans.itertuples()]
    trans["transfer_penalty_pct"] = (trans["mae"] / trans["mae_in_domain"] - 1) * 100

    table_dir.mkdir(parents=True, exist_ok=True)
    rnd = lambda d: d.round({c: 3 for c in d.select_dtypes("number").columns if c not in ("n", "n_days", "n_train")})
    rnd(pooled).to_csv(table_dir / "e5_1_pooled_by_unit.csv", index=False, encoding="utf-8-sig")
    rnd(pooled_cond).to_csv(table_dir / "e5_1_pooled_by_unit_condition.csv", index=False, encoding="utf-8-sig")
    rnd(trans).to_csv(table_dir / "e5_2_transfer.csv", index=False, encoding="utf-8-sig")
    preds.to_parquet(processed_dir / "predictions_e5.parquet", index=False)
    save_json(
        {
            "experiment": "E5 spatial generalization",
            "feature_set": feature_set,
            "feature_set_reason": "ablation val MAE: RF set_A 7.529 vs set_B 7.471 (0.8% 차, 날짜 부트스트랩 95% CI [-0.30, +0.17]로 우연과 구분 불가, results/tables/set_selection_val.csv) → 단순성 원칙으로 set_A",
            "models": list(models),
            "params": {m: params[m] for m in models},
            "procedure": "train+val 로 학습(재튜닝 없음) → test 평가. 전이는 원천 지역 train+val 만으로 학습",
            "id_features_removed_in_no_id": ID_FEATURES,
            "spike_definition": f"실제 ≥ rolling_mean_28 × {SPIKE_RATIO} 그리고 ≥ {SPIKE_MIN}건",
            "primary_pair": list(primary_pair),
            "env": _env_versions(),
        },
        table_dir / "e5_config.json",
    )
    show = pooled[pooled["unit"] != "전체"].pivot(index="unit", columns="model", values="mae").round(2)
    log.info(f"E5-1 통합 모델 test MAE\n{show.to_string()}")
    for m in models:
        mat = trans[(trans.variant == "with_id") & (trans.level == "district") & (trans.model == m)].pivot(
            index="source", columns="target", values="mae"
        )
        log.info(f"E5-2 전이 MAE ({m}, with_id, 행=학습 자치구, 열=평가 자치구)\n{mat.round(2).to_string()}")
    return {"pooled": pooled, "pooled_condition": pooled_cond, "transfer": trans}


def _env_versions() -> dict[str, str]:
    import sklearn

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="따릉이 수요 예측 실험")
    sub = p.add_subparsers(dest="cmd", required=True)
    e1 = sub.add_parser("e1", help="모델 비교 (Baseline / Ridge / RF / HGB)")
    e1.add_argument("--feature-set", default="set_C", choices=["set_A", "set_B", "set_C"])
    e1.add_argument("--models", nargs="+", default=["ridge", "rf", "hgb"], choices=list(PARAM_GRIDS))
    e1.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    e1.add_argument("--table-dir", type=Path, default=TABLE_DIR)
    ab = sub.add_parser("ablation", help="E2~E4 피처 그룹 ablation (Set A → B → C)")
    ab.add_argument("--models", nargs="+", default=["ridge", "rf", "hgb"], choices=list(PARAM_GRIDS))
    ab.add_argument("--n-boot", type=int, default=2000)
    ab.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    ab.add_argument("--table-dir", type=Path, default=TABLE_DIR)
    e5 = sub.add_parser("e5", help="E5 공간 일반화: 통합 모델 권역별 성능 + 자치구·유형 간 전이")
    e5.add_argument("--feature-set", default="set_A", choices=["set_A", "set_B", "set_C"])
    e5.add_argument("--models", nargs="+", default=["rf", "ridge"], choices=list(PARAM_GRIDS))
    e5.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    e5.add_argument("--table-dir", type=Path, default=TABLE_DIR)
    a = p.parse_args(argv)
    if a.cmd == "e1":
        run_e1(a.processed_dir, a.table_dir, a.feature_set, tuple(a.models))
    elif a.cmd == "ablation":
        run_ablation(a.processed_dir, a.table_dir, tuple(a.models), n_boot=a.n_boot)
    elif a.cmd == "e5":
        run_e5(a.processed_dir, a.table_dir, a.feature_set, tuple(a.models))
    return 0


if __name__ == "__main__":
    sys.exit(main())
