"""실험 결과 그림 — 논문 그림 스타일로 통일.

스타일
  * Times New Roman(세리프), 흑백 위주. 예측선처럼 꼭 구분해야 하는 한 계열만 matplotlib 기본 파랑(C0)
  * 왼쪽·아래 축선과 바깥 눈금, 격자 없음, 0 기준선은 회색 점선
  * 패널 제목은 "(a) ..." 왼쪽 정렬, 그림 아래 "Notes:" 줄에 정의·표본·출처
  * 표식: 채운 점 = 주 모델(Random Forest), 빈 점 = 비교 대상
  * 그림 안 글자는 영어 (논문 그림 관례), 자치구는 로마자 표기

사용법
  python -m utils.figures            # results/figures/fig00~fig13 생성
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from utils.config import ANALYSIS_END, ANALYSIS_START, FIGURE_DIR, PROCESSED_DIR, RAW_DIR, TABLE_DIR, WEATHER_SUBDIR

INK, DARK, MID, LIGHT, BAND = "black", "0.3", "0.6", "0.82", "0.92"
ACCENT = "#1f77b4"  # matplotlib 기본 파랑 (C0): 모델 예측선에만 사용
EN = {"강남구": "Gangnam", "영등포구": "Yeongdeungpo", "마포구": "Mapo", "광진구": "Gwangjin"}
DISTRICT_ORDER = ["강남구", "영등포구", "마포구", "광진구"]
BUSINESS = {"강남구", "영등포구"}
MODEL_EN = {"baseline": "Baseline (lag 7)", "ridge": "Ridge", "rf": "Random Forest", "hgb": "Gradient Boosting"}
MODEL_STYLE = {
    "rf": {"color": INK, "marker": "o", "mfc": INK, "ls": "-"},
    "ridge": {"color": INK, "marker": "o", "mfc": "white", "ls": "--"},
    "hgb": {"color": "0.45", "marker": "s", "mfc": "0.45", "ls": ":"},
}


# =========================================================================== style
def setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 11,
            "axes.titlesize": 12,
            "axes.titleweight": "normal",
            "axes.titlelocation": "left",
            "axes.titlepad": 8,
            "axes.labelsize": 11,
            "axes.linewidth": 0.8,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.unicode_minus": True,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 10.5,
            "ytick.labelsize": 10.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 4,
            "ytick.major.size": 4,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "legend.frameon": False,
            "legend.fontsize": 10.5,
            "legend.handlelength": 1.8,
            "savefig.dpi": 300,
        }
    )
    return plt


def _save(fig, fig_dir: Path, name: str, transparent: bool = False) -> Path:
    fig_dir.mkdir(parents=True, exist_ok=True)
    path = fig_dir / name
    fig.savefig(path, bbox_inches="tight", facecolor="none" if transparent else "white", pad_inches=0.05,
                transparent=transparent)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def _notes(fig, text: str, pad_pt: float = 10):
    """그림 아래 'Notes:' 줄. 모든 축(눈금 글자 포함)보다 아래, 첫 축의 왼쪽 선에 맞춘다."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    axes = [a for a in fig.axes if a.get_visible()]
    y_px = min(a.get_tightbbox(r).y0 for a in axes)
    x0 = min(a.get_position().x0 for a in axes if a.get_label() != "<colorbar>")
    y = (y_px - pad_pt * fig.dpi / 72) / fig.bbox.height
    fig.text(x0, y, "Notes: " + text, ha="left", va="top", fontsize=10, linespacing=1.4)


def _m(s: str) -> str:
    """숫자 문자열의 하이픈을 수학 마이너스(−)로."""
    return s.replace("-", "−")


def _date_axis(ax, months=(1, 4, 7, 10), fmt="%Y-%m"):
    import matplotlib.dates as mdates

    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=list(months)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter(fmt))


def _load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _split_lines(ax, sp: dict, labels: dict, y=1.02):
    """학습·검증·시험 경계를 점선으로, 구간 이름을 축 위에 적는다."""
    for b in (sp["train"][1], sp["val"][1]):
        ax.axvline(pd.Timestamp(b) + pd.Timedelta(hours=12), color=DARK, lw=0.8, ls="--", zorder=1)
    for key, label in labels.items():
        a, b = (pd.Timestamp(v) for v in sp[key])
        ax.text(a + (b - a) / 2, y, label, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=10.5)


# =========================================================================== fig00 데이터 가용 기간
def fig_data_coverage(plt, fig_dir, table_dir, raw_dir, processed_dir):
    import matplotlib.dates as mdates

    w_files = sorted((raw_dir / WEATHER_SUBDIR).glob("*.csv"))
    aq_files = sorted((processed_dir / "_cache").glob("air_*.parquet"))
    if not (w_files and aq_files and (table_dir / "api_availability_blocks.json").exists()):
        print("fig00 생략: data/raw 기상 자료·대기질 캐시가 없음")
        return None
    blocks = sorted(_load_json(table_dir / "api_availability_blocks.json")["blocks"], key=lambda b: b["start"])
    w = pd.concat([pd.read_csv(f, usecols=["일시"], encoding="utf-8-sig") for f in w_files])
    w_dates = pd.to_datetime(w["일시"])
    aq = pd.concat([pd.read_parquet(f, columns=["date"]) for f in aq_files])
    rows = [
        ("Bike rentals (API 15126639)", [(b["start"], b["end"]) for b in blocks], MID),
        ("Weather (KMA ASOS 108)", [(w_dates.min(), w_dates.max())], MID),
        ("Air quality (AirKorea)", [(aq["date"].min(), aq["date"].max())], MID),
        ("Analysis window", [(ANALYSIS_START, ANALYSIS_END)], INK),
    ]
    fig, ax = plt.subplots(figsize=(10.0, 2.0))
    for i, (_, spans, color) in enumerate(rows):
        y = len(rows) - 1 - i
        for a, b in spans:
            a, b = pd.Timestamp(a), pd.Timestamp(b)
            ax.barh(y, (b - a).days + 1, left=a, height=0.5, color=color, lw=0)
    ax.set_yticks(range(len(rows))[::-1], [r[0] for r in rows])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlim(pd.Timestamp("2023-01-01"), pd.Timestamp("2026-12-31"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
    gaps = [(pd.Timestamp(p["end"]) + pd.Timedelta(days=1), pd.Timestamp(n["start"]) - pd.Timedelta(days=1))
            for p, n in zip(blocks[:-1], blocks[1:])]
    a0, a1 = pd.Timestamp(ANALYSIS_START), pd.Timestamp(ANALYSIS_END)
    text = (f"Gray bars: dates covered by each source. Black bar: analysis window, {a0:%Y-%m-%d} to {a1:%Y-%m-%d} "
            f"({(a1 - a0).days + 1} days).")
    if gaps:
        g = max(gaps, key=lambda t: t[1] - t[0])
        text += f"\nThe rental API returns only zeros from {g[0]:%Y-%m-%d} to {g[1]:%Y-%m-%d}. Air-quality data for 2025–2026 are provisional."
    _notes(fig, text)
    return _save(fig, fig_dir, "fig00_data_coverage.png")


# =========================================================================== fig01 일별 수요 + 분할
def fig_daily_demand(plt, fig_dir, processed_dir):
    p = pd.read_parquet(processed_dir / "panel_full.parquet", columns=["date", "rental_count"])
    daily = p.groupby("date")["rental_count"].sum(min_count=1)
    daily = daily.reindex(pd.date_range(daily.index.min(), daily.index.max()))
    sp = _load_json(processed_dir / "split_info.json")
    fig, ax = plt.subplots(figsize=(10.0, 2.7))
    ax.axvspan(daily.index.min(), pd.Timestamp(sp["warmup_until"]) + pd.Timedelta(hours=12), color=BAND, lw=0, zorder=0)
    ax.plot(daily.index, daily.values / 1000, color=INK, lw=0.9, zorder=2)
    _split_lines(ax, sp, {"train": "Train (70%)", "val": "Validation (15%)", "test": "Test (15%)"})
    ax.set_ylabel("Daily rentals (thousands)")
    ax.set_ylim(0, daily.max() / 1000 * 1.08)
    ax.set_xlim(daily.index.min() - pd.Timedelta(days=3), daily.index.max() + pd.Timedelta(days=3))
    _date_axis(ax)
    _notes(fig, "Sum over all stations in the four study districts. Breaks in the line are outage days with no records.\n"
                "The shaded first 28 days only provide history for the lag features.")
    return _save(fig, fig_dir, "fig01_daily_demand.png")


# =========================================================================== fig02 수요 패턴
def fig_demand_patterns(plt, fig_dir, processed_dir):
    m = pd.read_parquet(processed_dir / "model_table.parquet",
                        columns=["district_type", "is_offday", "rental_count", "eval_precipitation"])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.3})
    g = m.groupby(["district_type", "is_offday"])["rental_count"].mean().unstack()
    types = ["업무·교통", "한강·대학가·주거"]
    x = np.arange(len(types))
    for j, (col, label, fc) in enumerate([(0, "Weekday", INK), (1, "Weekend/holiday", "white")]):
        bars = a1.bar(x + (j - 0.5) * 0.34, g.loc[types, col].to_numpy(), 0.32, color=fc, edgecolor=INK, lw=0.8,
                      label=label)
        a1.bar_label(bars, fmt="%.0f", padding=2, fontsize=10)
    a1.legend(loc="upper left", ncols=2, bbox_to_anchor=(0, 1.0))
    a1.set_ylim(0, g.to_numpy().max() * 1.3)
    a1.set_xticks(x, ["Business/transit\n(Gangnam, Yeongdeungpo)", "Riverside/university\n(Mapo, Gwangjin)"])
    a1.set_ylabel("Mean daily rentals per station")
    a1.set_title("(a) Day type")

    bins = pd.cut(m["eval_precipitation"], [-0.01, 0.099, 9.99, 1e4], labels=["None\n(<0.1 mm)", "Light\n(0.1–10 mm)",
                                                                              "Heavy\n(≥10 mm)"])
    r = m.groupby(bins, observed=True)["rental_count"].mean()
    bars = a2.bar(range(len(r)), r.to_numpy(), 0.55, color=MID, edgecolor=INK, lw=0.8)
    a2.bar_label(bars, fmt="%.0f", padding=2, fontsize=10)
    a2.set_xticks(range(len(r)), r.index)
    a2.set_ylim(0, g.to_numpy().max() * 1.3)
    a2.set_title("(b) Same-day precipitation")
    _notes(fig, "Means over all station-days in the modeling table (train, validation and test periods).")
    return _save(fig, fig_dir, "fig02_demand_patterns.png")


# =========================================================================== fig03 E1 모델 비교
def fig_model_comparison(plt, fig_dir, table_dir):
    r = pd.read_csv(table_dir / "e1_set_C_model_comparison.csv")
    nb_path = table_dir / "naive_baselines.csv"  # python -m exp.exp_supplementary
    nb = pd.read_csv(nb_path).set_index(["split", "rule"]) if nb_path.exists() else None
    rules = {"ma28": "rolling_mean_28", "wk4": "weekday_mean_4w"}
    rules = {k: v for k, v in rules.items() if nb is not None and ("test", v) in nb.index}
    order = ["baseline", *rules, "ridge", "rf", "hgb"]
    names = {"baseline": "Baseline (lag 7)", "ma28": "28-day mean", "wk4": "4-week same weekday",
             "ridge": "Ridge", "rf": "Random Forest", "hgb": "Gradient Boosting"}
    hatches = {"ma28": "////", "wk4": "...."}
    fig, axes = plt.subplots(2, 1, figsize=(4.8, 5.2), sharex=True, gridspec_kw={"hspace": 0.4})
    xmax = r["mae"].max() * 1.5
    for ax, sp, title in zip(axes, ["val", "test"], ["(a) Validation period", "(b) Test period"]):
        d = r[r["split"] == sp].set_index("model")
        vals = {k: d.loc[k, "mae"] for k in ("baseline", "ridge", "rf", "hgb")}
        for k, v in rules.items():
            vals[k] = nb.loc[(sp, v), "mae"]
        best = min(("ridge", "rf", "hgb"), key=vals.get)
        y = np.arange(len(order))[::-1]
        fcs = ["white" if k in ("baseline", *rules) else (INK if k == best else LIGHT) for k in order]
        hatch = [hatches.get(k) for k in order]
        bars = ax.barh(y, [vals[k] for k in order], 0.6, color=fcs, edgecolor=INK, lw=0.8)
        for b, h in zip(bars, hatch):
            if h:
                b.set_hatch(h)
        for yi, k in zip(y, order):
            v = vals[k]
            imp = (1 - v / vals["baseline"]) * 100
            ax.text(v + xmax * 0.015, yi, f"{v:.2f}" if k == "baseline" else _m(f"{v:.2f} (-{imp:.0f}%)"),
                    va="center", fontsize=10)
        ax.set_yticks(y, [names[k] for k in order])
        ax.tick_params(axis="y", length=0)
        ax.set_title(title)
    axes[1].set_xlim(0, xmax)
    axes[1].set_xlabel("MAE (rentals per station-day)")
    _notes(fig, "Models use feature Set C. Percentages are reductions from the\n"
                "baseline. White: simple rules. Black bar: lowest model MAE.")
    return _save(fig, fig_dir, "fig03_model_comparison.png")


# =========================================================================== fig04 ablation
def fig_ablation(plt, fig_dir, table_dir):
    r = pd.read_csv(table_dir / "ablation_results.csv")
    t = r[r["split"] == "test"].pivot(index="model", columns="feature_set", values="mae")[["set_A", "set_B", "set_C"]]
    fig, ax = plt.subplots(figsize=(4.8, 3.3))
    x = np.arange(3)
    for k in ["rf", "ridge", "hgb"]:
        st = MODEL_STYLE[k]
        ax.plot(x, t.loc[k].to_numpy(), color=st["color"], ls=st["ls"], lw=1.1, marker=st["marker"], ms=6.5,
                mfc=st["mfc"], mec=st["color"], mew=1.0, label=MODEL_EN[k])
    ax.set_xticks(x, ["Set A\n(base)", "Set B\n(+ weather)", "Set C\n(+ air quality)"])
    ax.set_xlim(-0.3, 2.3)
    lo, hi = t.to_numpy().min(), t.to_numpy().max()
    ax.set_ylim(lo - (hi - lo) * 0.6, hi + (hi - lo) * 0.25)
    ax.set_ylabel("Test MAE")
    ax.legend(loc="lower right")
    _notes(fig, "Test period (82 days). Lower is better.")
    return _save(fig, fig_dir, "fig04_ablation.png")


# =========================================================================== fig05 날씨 효과 (조건별)
def fig_weather_effect(plt, fig_dir, table_dir):
    """Set B − Set A 의 test MAE 변화. 어제 비 × 오늘 비 네 칸 (weather_rain_transition.csv, exp.exp_supplementary)."""
    c = pd.read_csv(table_dir / "ablation_by_condition.csv")
    tpath = table_dir / "weather_rain_transition.csv"
    rows = [("All days", c[c["condition"] == "전체"].set_index("model"), "delta_B_minus_A")]
    if tpath.exists():
        t = pd.read_csv(tpath)
        for yd, td, lab in [("dry", "dry", "Dry → dry"), ("rain", "dry", "Rain → dry"),
                            ("dry", "rain", "Dry → rain"), ("rain", "rain", "Rain → rain")]:
            rows.append((lab, t[(t["yesterday"] == yd) & (t["today"] == td)].set_index("model"), "delta_mae"))
    models = ["rf", "ridge", "hgb"]
    fig, ax = plt.subplots(figsize=(5.6, 3.5))
    ylabels = []
    for i, (lab, sub, col) in enumerate(rows):
        y0 = len(rows) - 1 - i
        ylabels.append(f"{lab}\n{int(sub['n_days'].iloc[0])} days")
        for j, k in enumerate(models):
            st = MODEL_STYLE[k]
            ax.plot(sub.loc[k, col], y0 + (1 - j) * 0.22, ls="none", marker=st["marker"], ms=6.5,
                    mfc=st["mfc"], mec=st["color"], mew=1.0, label=MODEL_EN[k] if i == 0 else None)
    ax.axvline(0, color=DARK, lw=0.8, ls="--", zorder=0)
    ax.axhline(len(rows) - 1.5, color=LIGHT, lw=0.8, zorder=0)
    ax.set_yticks(range(len(rows))[::-1], ylabels)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("Change in test MAE, Set B − Set A\n← fewer errors          more errors →")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncols=3, handletextpad=0.3, columnspacing=1.0)
    _notes(fig, "Rows: rain on prediction day D → rain on target day D+1 (rain = 0.1 mm or more).\n"
                "Set B adds day D's weather to Set A.")
    return _save(fig, fig_dir, "fig05_weather_effect.png")


# =========================================================================== fig06 자치구별
def fig_district(plt, fig_dir, table_dir):
    p = pd.read_csv(table_dir / "e5_1_pooled_by_unit.csv")
    d = p[(p["model"] == "rf") & p["unit"].isin(DISTRICT_ORDER)].set_index("unit").loc[DISTRICT_ORDER]
    fcs = [INK if u in BUSINESS else "white" for u in DISTRICT_ORDER]
    fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.5), sharey=True, gridspec_kw={"wspace": 0.25})
    specs = [("y_mean", "(a) Mean daily rentals", "{:.0f}"), ("mae", "(b) MAE", "{:.1f}"),
             ("rel_mae_pct", "(c) MAE / mean (%)", "{:.0f}")]
    y = np.arange(4)[::-1]
    for ax, (col, title, fmt) in zip(axes, specs):
        ax.barh(y, d[col], 0.6, color=fcs, edgecolor=INK, lw=0.8)
        for yi, v in zip(y, d[col]):
            ax.text(v + d[col].max() * 0.03, yi, fmt.format(v), va="center", fontsize=10)
        ax.set_xlim(0, d[col].max() * 1.3)
        ax.set_title(title)
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, [EN[u] for u in DISTRICT_ORDER])
    _notes(fig, "Random Forest (Set A) trained on all four districts, evaluated per district in the test period.\n"
                "Black: business/transit districts. White: riverside/university districts.")
    return _save(fig, fig_dir, "fig06_district.png")


# =========================================================================== fig07 전이 행렬
def fig_transfer(plt, fig_dir, table_dir):
    t = pd.read_csv(table_dir / "e5_2_transfer.csv")
    t = t[t["level"] == "district"]
    panels = [("rf", "with_id", "(a) Random Forest"), ("ridge", "with_id", "(b) Ridge"),
              ("ridge", "no_id", "(c) Ridge, no location features")]
    vmax = 60
    fig, axes = plt.subplots(1, 3, figsize=(10.4, 3.2), gridspec_kw={"wspace": 0.12})
    labels = [EN[u] for u in DISTRICT_ORDER]
    im = None
    for n, (ax, (m, v, title)) in enumerate(zip(axes, panels)):
        mat = t[(t["model"] == m) & (t["variant"] == v)].pivot(index="source", columns="target",
                                                                values="transfer_penalty_pct")
        mat = mat.loc[DISTRICT_ORDER, DISTRICT_ORDER].to_numpy().astype(float)
        np.fill_diagonal(mat, np.nan)
        im = ax.imshow(np.clip(mat, -vmax, vmax), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(4):
            for j in range(4):
                if i == j:
                    ax.text(j, i, "–", ha="center", va="center", fontsize=10.5, color=DARK)
                    continue
                val = mat[i, j]
                ax.text(j, i, _m(f"{val:+.0f}"), ha="center", va="center", fontsize=10.5,
                        color="white" if abs(val) > 0.6 * vmax else INK)
        ax.set_xticks(range(4), labels, rotation=30, ha="right", rotation_mode="anchor")
        ax.set_yticks(range(4), labels if n == 0 else [])
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
        ax.set_title(title)
        ax.set_xlabel("Target district")
    axes[0].set_ylabel("Source district")
    cb = fig.colorbar(im, ax=list(axes), fraction=0.025, pad=0.02)
    cb.set_label("Transfer penalty (%)")
    cb.outline.set_linewidth(0.6)
    cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: _m(f"{v:.0f}")))
    _notes(fig, "Transfer penalty = MAE when trained on the source district / MAE when trained on the target district − 1 (%).\n"
                "Test period. Colors are capped at ±60%.")
    return _save(fig, fig_dir, "fig07_transfer.png")


# =========================================================================== fig08~09, 12 오류 분석
COND_KEEP = [
    ("평일", "Weekday"),
    ("주말·공휴일", "Weekend/holiday"),
    ("비우천 (<0.1mm)", "No rain (<0.1 mm)"),
    ("약한 비 (0.1~10mm)", "Light rain (0.1–10 mm)"),
    ("강한 비 (≥10mm)", "Heavy rain (≥10 mm)"),
    ("급증 (≥28일 평균×2)", "Surge (≥2× 28-day mean)"),
]


def fig_error_conditions(plt, fig_dir, bd: pd.DataFrame):
    b = bd.set_index("group")
    keep = [(g, lab) for g, lab in COND_KEEP if g in b.index]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 3.2), gridspec_kw={"wspace": 0.75})
    y = np.arange(len(keep))[::-1]
    whole = b.loc["전체", "mae_main"]
    for yi, (g, _) in zip(y, keep):
        v, base = b.loc[g, "mae_main"], b.loc[g, "mae_baseline"]
        a1.plot([v, base], [yi, yi], color=LIGHT, lw=1.5, zorder=1)
        a1.plot(base, yi, ls="none", marker="o", ms=6.5, mfc="white", mec=INK, mew=1.0, zorder=2)
        a1.plot(v, yi, ls="none", marker="o", ms=6.5, mfc=INK, mec=INK, zorder=3)
        a1.text(max(v, base) + 1.2, yi, f"{v:.1f}", va="center", fontsize=10)
    a1.axvline(whole, color=DARK, lw=0.8, ls="--", zorder=0)
    a1.text(whole + 0.6, len(keep) - 0.55, f"all days {whole:.1f}", fontsize=9.5, color=DARK, va="bottom")
    a1.plot([], [], ls="none", marker="o", ms=6.5, mfc=INK, mec=INK, label="Random Forest")
    a1.plot([], [], ls="none", marker="o", ms=6.5, mfc="white", mec=INK, label="Baseline")
    a1.legend(loc="upper right", handletextpad=0.3)
    a1.set_yticks(y, [lab for _, lab in keep])
    a1.tick_params(axis="y", length=0)
    a1.set_xlim(0, max(b.loc[[g for g, _ in keep], ["mae_main", "mae_baseline"]].max()) * 1.18)
    a1.set_ylim(-0.6, len(keep) - 0.2)
    a1.set_xlabel("MAE")
    a1.set_title("(a) MAE by condition")

    rows = [(g, lab) for g, lab in keep if g != "평일"]
    y2 = np.arange(len(rows))[::-1]
    for yi, (g, _) in zip(y2, rows):
        rs, es = b.loc[g, "row_share_pct"], b.loc[g, "error_share_pct"]
        a2.plot([rs, es], [yi, yi], color=LIGHT, lw=1.5, zorder=1)
        a2.plot(rs, yi, ls="none", marker="o", ms=6.5, mfc="white", mec=INK, mew=1.0, zorder=2)
        a2.plot(es, yi, ls="none", marker="o", ms=6.5, mfc=INK, mec=INK, zorder=3)
        a2.text(max(rs, es) + 2.0, yi, f"{es:.0f}%", va="center", fontsize=10)
    a2.plot([], [], ls="none", marker="o", ms=6.5, mfc="white", mec=INK, label="Share of station-days")
    a2.plot([], [], ls="none", marker="o", ms=6.5, mfc=INK, mec=INK, label="Share of total error")
    a2.legend(loc="lower right", handletextpad=0.3)
    a2.set_yticks(y2, [lab for _, lab in rows])
    a2.tick_params(axis="y", length=0)
    a2.set_xlim(0, 90)
    a2.set_ylim(-0.6, len(rows) - 0.2)
    a2.set_xlabel("Share (%)")
    a2.set_title("(b) Station-day share vs. error share")
    _notes(fig, "Test period (82 days). Random Forest with Set A. Numbers: Random Forest MAE in (a), share of total error in (b).\n"
                "Surge: actual rentals at least twice the station's 28-day mean and at least 20.")
    return _save(fig, fig_dir, "fig08_error_conditions.png")


def fig_test_daily(plt, fig_dir, df: pd.DataFrame, top_days: pd.DataFrame | None = None):
    import matplotlib.dates as mdates
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    daily = df.groupby("date").agg(actual=("y", "sum"), main=("pred_main", "sum"), base=("pred_baseline", "sum"),
                                   rain=("eval_precipitation", "first"))
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10.0, 3.9), sharex=True,
                                 gridspec_kw={"height_ratios": [3.0, 1.1], "hspace": 0.32})
    k = 1000
    heavy = daily[daily["rain"] >= 10]
    for ax in (a1, a2):
        for t in heavy.index:
            ax.axvspan(t - pd.Timedelta(hours=12), t + pd.Timedelta(hours=12), color=BAND, lw=0, zorder=0)
    a1.plot(daily.index, daily["base"] / k, color=MID, lw=1.0, ls="--")
    a1.plot(daily.index, daily["main"] / k, color=ACCENT, lw=1.3)
    a1.plot(daily.index, daily["actual"] / k, color=INK, lw=1.3)
    a1.set_ylim(0, daily[["actual", "main", "base"]].max().max() / k * 1.4)
    a1.set_ylabel("Rentals (thousands)")
    a1.set_title("(a) Daily rentals, all stations")
    a1.legend(handles=[Line2D([], [], color=INK, lw=1.3, label="Actual"),
                       Line2D([], [], color=ACCENT, lw=1.3, label="Random Forest"),
                       Line2D([], [], color=MID, lw=1.0, ls="--", label="Baseline (lag 7)"),
                       Patch(color=BAND, label="Heavy rain day (≥10 mm)")],
              loc="upper left", ncols=4, columnspacing=1.4)
    a2.bar(daily.index, daily["rain"].fillna(0), color=DARK, width=0.7, lw=0, zorder=2)
    a2.set_ylim(0, daily["rain"].max() * 1.15)
    a2.set_ylabel("mm")
    a2.set_title("(b) Same-day precipitation (Seoul, ASOS 108)")
    a2.set_xlim(daily.index.min() - pd.Timedelta(days=1), daily.index.max() + pd.Timedelta(days=1))
    a2.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15]))
    a2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    _notes(fig, "Predictions for day t use information up to day t−1 only, so the model does not know the same-day rain.")
    return _save(fig, fig_dir, "fig09_test_daily.png")


def fig_relmae_heatmap(plt, fig_dir, cross: pd.DataFrame):
    piv = cross.assign(col=cross["day_type"] + "·" + cross["rain"]).pivot(index="district", columns="col",
                                                                           values="rel_mae_main_pct")
    order = [c for c in ("평일·비우천", "주말·공휴일·비우천", "평일·우천", "주말·공휴일·우천") if c in piv.columns]
    rows = [d for d in DISTRICT_ORDER if d in piv.index]
    piv = piv.loc[rows, order]
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    im = ax.imshow(piv.to_numpy(), cmap="Reds", vmin=0, vmax=100, aspect="auto")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            if pd.notna(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=10.5, color="white" if v > 60 else INK)
    labels = {"평일·비우천": "Weekday\nno rain", "주말·공휴일·비우천": "Weekend/holiday\nno rain",
              "평일·우천": "Weekday\nrain", "주말·공휴일·우천": "Weekend/holiday\nrain"}
    ax.set_xticks(range(len(order)), [labels[c] for c in order])
    ax.set_yticks(range(len(rows)), [EN[r] for r in rows])
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    cb.set_label("MAE / mean rentals (%)")
    cb.outline.set_linewidth(0.6)
    _notes(fig, "Random Forest (Set A), test period. Rain: same-day precipitation ≥0.1 mm.")
    return _save(fig, fig_dir, "fig12_relmae_heatmap.png")


def error_figures(df: pd.DataFrame, bd: pd.DataFrame, cross: pd.DataFrame, fig_dir: Path) -> list[Path]:
    plt = setup()
    return [fig_error_conditions(plt, fig_dir, bd), fig_test_daily(plt, fig_dir, df), fig_relmae_heatmap(plt, fig_dir, cross)]


# =========================================================================== fig10 신규 대여소 사례
def fig_station_story(plt, fig_dir, processed_dir, station_key: str = "5515."):
    import matplotlib.dates as mdates

    p = pd.read_parquet(processed_dir / "panel_full.parquet", columns=["station_id", "station_name", "date", "rental_count", "eval_precipitation"])
    s = p[p["station_name"].astype(str).str.startswith(station_key)].set_index("date").sort_index()
    sid = s["station_id"].iat[0]
    pr = pd.read_parquet(processed_dir / "predictions_ablation.parquet", columns=["station_id", "date", "pred_rf__set_A"])
    pr = pr[pr["station_id"] == sid].set_index("date")["pred_rf__set_A"]
    sp = _load_json(processed_dir / "split_info.json")
    first = s.index[s["rental_count"].fillna(0) > 0].min()
    fig, ax = plt.subplots(figsize=(7.6, 3.2))
    ax.plot(s.index, s["rental_count"], color=INK, lw=1.0, label="Actual")
    ax.plot(pr.index, pr.values, color=ACCENT, lw=1.3, label="Random Forest")
    _split_lines(ax, {"train": [s.index.min(), sp["train"][1]], "val": sp["val"], "test": sp["test"]},
                 {"train": "Train", "val": "Validation", "test": "Test"})
    ymax = s["rental_count"].max()
    for d, txt, ty in [("2026-05-05", "Children's Day (May 5): actual {a:,.0f}, predicted {p:,.0f}", 1.04),
                       ("2026-05-03", "Rainy Sunday, {r:.1f} mm (May 3): actual {a:,.0f}, predicted {p:,.0f}", 0.87)]:
        t = pd.Timestamp(d)
        a, pv = s.loc[t, "rental_count"], pr.loc[t]
        ax.plot(t, a, ls="none", marker="o", ms=6, mfc="white", mec=INK, mew=1.0, zorder=4)
        ax.annotate(txt.format(a=a, p=pv, r=s.loc[t, "eval_precipitation"]), (t, a), xytext=(pd.Timestamp("2025-10-24"), ymax * ty),
                    textcoords="data", fontsize=9.5, ha="left", va="center", zorder=5,
                    bbox={"boxstyle": "square,pad=0.15", "fc": "white", "ec": "none"},
                    arrowprops={"arrowstyle": "-", "color": DARK, "lw": 0.6, "shrinkB": 4})
    ax.set_ylabel("Daily rentals")
    ax.set_ylim(0, ymax * 1.15)
    ax.set_xlim(s.index.min() - pd.Timedelta(days=3), s.index.max() + pd.Timedelta(days=3))
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[2, 4, 6, 8, 10, 12]))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    _notes(fig, f"Station 5515, Hangang Bus Mangwon pier (Mapo). First rental on {first:%Y-%m-%d},\n"
                "so the training data contain no spring days. Black: actual. Blue: Random Forest (Set A) prediction.")
    return _save(fig, fig_dir, "fig10_station_story.png")


# =========================================================================== fig11 오차 집중도
def fig_error_concentration(plt, fig_dir, table_dir):
    s = pd.read_csv(table_dir / "error_by_station.csv")
    tot = (s["mae_main"] * s["n"]).sort_values(ascending=False).to_numpy()
    cum = np.concatenate([[0], np.cumsum(tot) / tot.sum() * 100])
    x = np.linspace(0, 100, len(cum))
    fig, ax = plt.subplots(figsize=(4.0, 3.3))
    ax.plot([0, 100], [0, 100], color=MID, lw=0.8, ls="--")
    ax.plot(x, cum, color=INK, lw=1.3)
    i = int(round(len(tot) * 0.10))
    ax.plot(x[i], cum[i], ls="none", marker="o", ms=6, mfc=INK, mec=INK)
    ax.annotate(f"top 10% of stations:\n{cum[i]:.0f}% of total error", (x[i], cum[i]), xytext=(40, 20),
                textcoords="data", fontsize=10, va="center",
                arrowprops={"arrowstyle": "-", "color": DARK, "lw": 0.6, "shrinkB": 4})
    ax.set_xlabel("Stations, ranked by total error (%)")
    ax.set_ylabel("Cumulative share of error (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    _notes(fig, f"{len(tot)} stations, test period.\nDashed line: equal error at every station.")
    return _save(fig, fig_dir, "fig11_error_concentration.png")


# =========================================================================== fig13 최종 모델 vs 단순 규칙 (신뢰구간)
def fig_vs_rules(plt, fig_dir, table_dir):
    path = table_dir / "final_vs_rules.csv"  # python -m exp.exp_supplementary
    if not path.exists():
        return None
    r = pd.read_csv(path)
    order = [("lag_7", "Same weekday last week\n(baseline)"), ("rolling_mean_28", "28-day mean"),
             ("weekday_mean_4w", "4-week same-weekday\nmean")]
    fig, ax = plt.subplots(figsize=(5.6, 3.1))
    for i, (rule, lab) in enumerate(order):
        y0 = len(order) - 1 - i
        for sp, dy, mfc, col, name in (("val", 0.15, "white", DARK, "Validation (winter)"), ("test", -0.15, INK, INK, "Test (spring)")):
            row = r[(r["rule"] == rule) & (r["split"] == sp)].iloc[0]
            # 줄어든 오차 = 규칙 MAE − 모델 MAE (양수 = 모델이 덜 틀림)
            x, lo, hi = -row["delta_mae"], -row["delta_mae_ci_high"], -row["delta_mae_ci_low"]
            ax.plot([lo, hi], [y0 + dy] * 2, color=col, lw=1.4)
            ax.plot(x, y0 + dy, ls="none", marker="o", ms=6.5, mfc=mfc, mec=col, mew=1.1, label=name if i == 0 else None)
            ax.text(hi + 0.12, y0 + dy, f"{x:+.2f}", va="center", fontsize=9, color=col)
    ax.axvline(0, color=DARK, lw=0.8, ls="--", zorder=0)
    ax.set_yticks(range(len(order))[::-1], [lab for _, lab in order])
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("Errors avoided by the final model (MAE of rule − MAE of model)")
    ax.legend(loc="lower right", handletextpad=0.3)
    _notes(fig, "Final model: Random Forest, Set A. Lines: 95% CI from 2,000 day-level bootstrap resamples.\n"
                "Right of 0: the model makes fewer errors. A line crossing 0: no clear difference.")
    return _save(fig, fig_dir, "fig13_vs_rules.png")


# =========================================================================== main
def build_all(processed_dir: Path = PROCESSED_DIR, table_dir: Path = TABLE_DIR, fig_dir: Path = FIGURE_DIR,
              raw_dir: Path = RAW_DIR) -> list[Path]:
    from exp import exp_error_analysis as ea

    plt = setup()
    out = [
        fig_data_coverage(plt, fig_dir, table_dir, raw_dir, processed_dir),
        fig_daily_demand(plt, fig_dir, processed_dir),
        fig_demand_patterns(plt, fig_dir, processed_dir),
        fig_model_comparison(plt, fig_dir, table_dir),
        fig_ablation(plt, fig_dir, table_dir),
        fig_weather_effect(plt, fig_dir, table_dir),
        fig_district(plt, fig_dir, table_dir),
        fig_transfer(plt, fig_dir, table_dir),
        fig_station_story(plt, fig_dir, processed_dir),
        fig_error_concentration(plt, fig_dir, table_dir),
    ]
    out = [o for o in out + [fig_vs_rules(plt, fig_dir, table_dir)] if o is not None]
    df = ea.load_predictions(processed_dir, "rf", "set_A")
    out += error_figures(df, ea.breakdown(df), ea.cross_district(df), fig_dir)
    return sorted(out)


def main(argv: list[str] | None = None) -> int:
    for p in build_all():
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
