"""병합·전처리 파이프라인: 대여소 × 일자 패널 + 누수 없는 시차 피처.

시점 규약
  * 한 행의 date = 예측 대상일 t (= D+1). 예측은 t-1(= D) 하루가 끝난 시점에 수행한다고 가정.
  * 대여량 lag_k          = y[t-k]                       (k = 1, 7, 14)
  * rolling_mean_w        = mean(y[t-w .. t-1])          (shift(1) 후 rolling → t 당일 미포함)
  * 기상·대기질 *_lag1     = t-1 일자 관측값               (t 당일 실측은 피처 금지)
  * 달력 변수             = t 자체 (요일·공휴일은 사전에 확정된 정보)
  * eval_*                = t 당일 실제 기상 → 오류 분석(우천일 분해) 전용, 피처 목록에서 제외
  * 결측 보간은 과거 방향(ffill)만, 통계량(baseline 대체값)은 train 구간에서만 계산
  * 스케일링·인코딩은 모델 학습 단계에서 train 에만 fit (본 스크립트는 수행하지 않음)

입력 (data/raw)
  bike/seoul_rental_daily.csv      fetch_bike_data merge 결과
  bike/stations_seoul.csv          fetch_bike_data stations 결과
  bike/seoul_station_master.csv    (선택) 서울 열린데이터광장 대여소 정보 → 거치대 수
  weather/*.csv                    기상청 ASOS 108 시간자료(권장) 또는 일자료 CSV
  airquality/*.csv|*.xlsx          에어코리아 최종확정 측정자료
  holidays/holidays.csv            fetch_holidays 결과

출력
  data/processed/panel_full.parquet     전체 패널 (warm-up·결측 타깃 포함)
  data/processed/model_table.parquet    학습용 (split ∈ train/val/test)
  data/processed/feature_sets.json      Set A / B / C 피처 목록
  data/processed/split_info.json        시간순 분할 경계
  results/tables/data_quality_*.csv|json

사용법
  python -m data_provider.preprocess
  python -m data_provider.preprocess --districts 영등포구 마포구 --start 2024-03-01 --end 2026-10-31 --csv
"""
from __future__ import annotations

import argparse
import math
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from utils.config import (
    AIR_SUBDIR,
    ANALYSIS_END,
    ANALYSIS_START,
    AQ_NETWORK,
    ASOS_STATION_ID,
    BIKE_SUBDIR,
    DISTRICT_TYPES,
    DORMANT_RUN_DAYS,
    EXOG_FFILL_LIMIT,
    EXOG_LAG_DAYS,
    HOLIDAY_FILE,
    HOLIDAY_SUBDIR,
    LAGS,
    MIN_WEATHER_HOURS,
    PROCESSED_DIR,
    RAIN_THRESHOLD_MM,
    RANDOM_STATE,
    RAW_DIR,
    RENTAL_FILE,
    ROLLING_WINDOWS,
    SPLIT_RATIOS,
    STATION_MASTER_FILE,
    STATIONS_FILE,
    TABLE_DIR,
    TARGET_DISTRICTS,
    WARMUP_DAYS,
    WEATHER_SUBDIR,
    ZERO_FILL_ABSENT,
)
from utils.tools import get_logger, normalize_col, read_csv_auto, save_json

log = get_logger("preprocess", "preprocess.log")

WEATHER_VARS = [
    "temperature",
    "temp_max",
    "temp_min",
    "precipitation",
    "is_rain",
    "windspeed",
    "humidity",
    "visibility_km",
]
NO_FFILL_WEATHER = {"precipitation", "is_rain"}  # 강수는 지속성 가정이 부적절 → 전방 채움 금지
AQ_VARS = ["pm10", "pm25", "ozone"]
EVAL_WEATHER = ["precipitation", "is_rain", "temperature"]
CALENDAR_FEATURES = ["weekday", "month", "is_weekend", "is_holiday", "is_offday", "is_offday_lag1"]
CATEGORICAL_FEATURES = ["station_id", "district"]
TARGET = "rental_count"


def lagname(var: str) -> str:
    return f"{var}_lag{EXOG_LAG_DAYS}"


def rolling_min_periods(w: int) -> int:
    return math.ceil(w / 2)


@dataclass(frozen=True)
class RawPaths:
    root: Path

    @property
    def bike(self) -> Path:
        return self.root / BIKE_SUBDIR

    @property
    def weather(self) -> Path:
        return self.root / WEATHER_SUBDIR

    @property
    def air(self) -> Path:
        return self.root / AIR_SUBDIR

    @property
    def holidays(self) -> Path:
        return self.root / HOLIDAY_SUBDIR


# =========================================================================== loaders
def load_rentals(paths: RawPaths) -> pd.DataFrame:
    f = paths.bike / RENTAL_FILE
    if not f.exists():
        raise SystemExit(f"{f} 없음 → python -m data_provider.fetch_bike_data collect ... && python -m data_provider.fetch_bike_data merge")
    df = pd.read_csv(f, dtype={"station_id": str}, parse_dates=["date"], encoding="utf-8-sig")
    df = df.dropna(subset=["station_id", "date"]).drop_duplicates(["station_id", "date"], keep="last")
    if "return_count" not in df:
        df["return_count"] = np.nan
    log.info(f"대여 이력 {len(df):,}행, {df['station_id'].nunique()}개 대여소, {df['date'].min():%Y-%m-%d}~{df['date'].max():%Y-%m-%d}")
    return df[["station_id", "date", "rental_count", "return_count"]]


def load_station_master(path: Path) -> pd.DataFrame | None:
    """서울 열린데이터광장 '공공자전거 대여소 정보'(2단 헤더 가능) → station_no, rack_count."""
    try:
        raw = pd.read_excel(path, header=None, dtype=str) if path.suffix in (".xlsx", ".xls") else read_csv_auto(
            path, header=None, dtype=str
        )
    except Exception as e:  # noqa: BLE001 - 선택 입력이므로 실패해도 진행
        log.warning(f"대여소 마스터 읽기 실패({e}) → 거치대 수 없이 진행")
        return None
    hdr = next((i for i in range(min(10, len(raw))) if raw.iloc[i].astype(str).str.contains("대여소\\s*번호").any()), None)
    if hdr is None:
        log.warning("대여소 마스터에서 '대여소번호' 헤더를 찾지 못함 → 거치대 수 없이 진행")
        return None
    top = raw.iloc[hdr].ffill()
    sub = raw.iloc[hdr + 1] if hdr + 1 < len(raw) else pd.Series(dtype=str)
    has_sub = sub.astype(str).str.contains("LCD|QR", case=False).any()
    names = [f"{t}_{s}" if has_sub and isinstance(s, str) and s.strip() else str(t) for t, s in zip(top, sub)]
    df = raw.iloc[hdr + (2 if has_sub else 1):].copy()
    df.columns = [re.sub(r"\s+", "", n) for n in names]
    no_col = next(c for c in df.columns if "대여소번호" in c)
    rack_cols = [c for c in df.columns if "거치대" in c]
    out = pd.DataFrame({"station_no": df[no_col].astype(str).str.extract(r"(\d+)")[0]})
    if rack_cols:
        out["rack_count"] = df[rack_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=1)
    out = out.dropna(subset=["station_no"]).drop_duplicates("station_no", keep="last")
    log.info(f"대여소 마스터 {len(out)}개 (거치대 컬럼: {rack_cols})")
    return out


def load_stations(paths: RawPaths) -> pd.DataFrame:
    f = paths.bike / STATIONS_FILE
    if not f.exists():
        raise SystemExit(f"{f} 없음 → python -m data_provider.fetch_bike_data stations")
    st = pd.read_csv(f, dtype={"station_id": str, "station_no": str}, encoding="utf-8-sig")
    keep = [c for c in ["station_id", "station_no", "station_name", "district", "lat", "lon", "facility_type"] if c in st]
    st = st[keep].drop_duplicates("station_id", keep="last")
    master_path = next((p for p in paths.bike.glob(Path(STATION_MASTER_FILE).stem + ".*")), None)
    if master_path is not None:
        master = load_station_master(master_path)
        if master is not None and "rack_count" in master:
            st = st.merge(master, on="station_no", how="left")
            log.info(f"거치대 수 매칭률 {st['rack_count'].notna().mean():.1%}")
    return st


def load_weather(paths: RawPaths, station_id: int = ASOS_STATION_ID) -> pd.DataFrame | None:
    files = sorted(paths.weather.glob("*.csv"))
    if not files:
        log.warning(f"기상 CSV 없음({paths.weather}) → 기상 피처는 전부 결측(Set B = Set A)")
        return None
    raw = pd.concat([read_csv_auto(f) for f in files], ignore_index=True)
    cols = {normalize_col(c): c for c in raw.columns}
    if "지점" in cols:
        raw = raw[pd.to_numeric(raw[cols["지점"]], errors="coerce") == station_id]
    if "일시" not in cols:
        raise ValueError(f"기상 CSV에 '일시' 컬럼이 없습니다: {list(raw.columns)[:10]}")
    ts_str = raw[cols["일시"]].astype(str)
    ts = pd.to_datetime(ts_str, errors="coerce")

    def pick(*names: str) -> pd.Series:
        for n in names:
            if n in cols:
                return pd.to_numeric(raw[cols[n]], errors="coerce")
        return pd.Series(np.nan, index=raw.index)

    if ts_str.str.contains(":").any():  # 시간자료 → 일 집계
        h = pd.DataFrame(
            {
                "ts": ts,
                "temperature": pick("기온"),
                "precipitation": pick("강수량").fillna(0.0),  # ASOS: 무강수 시각은 공란
                "windspeed": pick("풍속"),
                "humidity": pick("습도"),
                "visibility_10m": pick("시정"),
            }
        ).dropna(subset=["ts"])
        # ASOS 시간자료의 HH:00 값은 직전 1시간(HH-1시 ~ HH시)의 관측이다. 기상청 일자료처럼 01~24시를 그날로 묶는다
        # (00:00 값 = 전날 24시). 대기질(측정일시 01~24, 24시는 그날)과 같은 기준.
        h = h.drop_duplicates("ts").assign(date=lambda d: (d["ts"] - pd.Timedelta(hours=1)).dt.normalize())
        d = h.groupby("date").agg(
            temperature=("temperature", "mean"),
            temp_max=("temperature", "max"),
            temp_min=("temperature", "min"),
            precipitation=("precipitation", "sum"),
            windspeed=("windspeed", "mean"),
            humidity=("humidity", "mean"),
            visibility_10m=("visibility_10m", "mean"),
            n_hours=("ts", "size"),
        )
        short = d["n_hours"] < MIN_WEATHER_HOURS
        d.loc[short, d.columns.drop("n_hours")] = np.nan
        if short.any():
            log.warning(f"기상 관측 {MIN_WEATHER_HOURS}시간 미만인 날 {int(short.sum())}일 → 결측 처리")
        granularity = "hourly"
    else:  # 일자료
        d = pd.DataFrame(
            {
                "date": ts.dt.normalize(),
                "temperature": pick("평균기온"),
                "temp_max": pick("최고기온"),
                "temp_min": pick("최저기온"),
                "precipitation": pick("일강수량").fillna(0.0),  # 무강수일은 공란
                "windspeed": pick("평균풍속"),
                "humidity": pick("평균상대습도"),
                "visibility_10m": pick("평균시정"),
            }
        ).dropna(subset=["date"])
        d = d.drop_duplicates("date").set_index("date")
        granularity = "daily"
    d["visibility_km"] = d["visibility_10m"] * 10 / 1000
    d["is_rain"] = np.where(d["precipitation"].isna(), np.nan, (d["precipitation"] >= RAIN_THRESHOLD_MM).astype(float))
    d = d.reset_index()[["date", *WEATHER_VARS]]
    empty = [c for c in WEATHER_VARS if d[c].isna().all()]
    log.info(f"기상 {granularity} 자료 {len(files)}개 파일 → {len(d)}일 ({d['date'].min():%Y-%m-%d}~{d['date'].max():%Y-%m-%d})")
    if empty:
        log.warning(f"기상 변수 전부 결측: {empty} (일자료에는 시정이 없음 → 시간자료 사용 권장)")
    return d


def _standardize_aq(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=lambda c: str(c).strip())
    cols = {normalize_col(c).upper(): c for c in df.columns}

    def col(*names: str) -> str | None:
        return next((cols[n] for n in names if n in cols), None)

    c_region, c_net, c_name = col("지역"), col("망"), col("측정소명")
    c_time, c_addr = col("측정일시"), col("주소")
    c_pm10, c_pm25, c_o3 = col("PM10"), col("PM25", "PM2.5"), col("O3")
    if c_region is None or c_time is None:
        raise ValueError(f"에어코리아 파일 형식 인식 실패: {list(df.columns)}")
    mask = df[c_region].astype(str).str.startswith("서울")
    if c_net is not None:
        mask &= df[c_net].astype(str).str.strip().eq(AQ_NETWORK)
    df = df[mask]
    district = df[c_region].astype(str).str.extract(r"(\S+구)")[0]
    if c_addr is not None:
        district = district.fillna(df[c_addr].astype(str).str.extract(r"서울\S*\s+(\S+구)")[0])
    # 측정일시 YYYYMMDDHH (HH = 01..24, 24시는 해당일 마지막 시간) → 앞 8자리가 소속 일자
    day = df[c_time].astype(str).str.replace(r"\D", "", regex=True).str[:8]
    out = pd.DataFrame(
        {
            "district": district,
            "station": df[c_name] if c_name else None,
            "date": pd.to_datetime(day, format="%Y%m%d", errors="coerce"),
            "pm10": pd.to_numeric(df[c_pm10], errors="coerce") if c_pm10 else np.nan,
            "pm25": pd.to_numeric(df[c_pm25], errors="coerce") if c_pm25 else np.nan,
            "ozone": pd.to_numeric(df[c_o3], errors="coerce") if c_o3 else np.nan,
        }
    )
    for c in AQ_VARS:
        out.loc[out[c] < 0, c] = np.nan  # -999 등 결측 코드
    return out.dropna(subset=["date"])


def _parse_aq_file(src: str, cache: str) -> str:
    """원본 1개 → 서울 도시대기 표준 형식 parquet 캐시 (병렬 작업자용, 모듈 최상위 함수)."""
    f = Path(src)
    raw = pd.read_excel(f, dtype=str) if f.suffix.lower() != ".csv" else read_csv_auto(f, dtype=str)
    _standardize_aq(raw).to_parquet(cache, index=False)
    return cache


def load_airquality(
    paths: RawPaths, cache_dir: Path, n_jobs: int | None = None
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    files = sorted(p for p in paths.air.glob("*") if p.suffix.lower() in (".csv", ".xlsx", ".xls"))
    if not files:
        log.warning(f"대기질 파일 없음({paths.air}) → 대기질 피처는 전부 결측(Set C = Set B)")
        return None, None
    cache_dir.mkdir(parents=True, exist_ok=True)
    caches = [cache_dir / f"air_{f.stem}_{int(f.stat().st_mtime)}.parquet" for f in files]
    todo = [(str(f), str(c)) for f, c in zip(files, caches) if not c.exists()]
    if todo:
        workers = min(len(todo), n_jobs or max((os.cpu_count() or 2) - 1, 1), 8)
        log.info(f"에어코리아 파일 {len(todo)}개 최초 파싱 (xlsx 1개 약 40초, 병렬 {workers}개) → {cache_dir}")
        if workers == 1:
            for s, c in todo:
                _parse_aq_file(s, c)
        else:
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(max_workers=workers) as ex:
                list(ex.map(_parse_aq_file, *zip(*todo)))
    aq = pd.concat([pd.read_parquet(c) for c in caches], ignore_index=True)
    by_district = aq.groupby(["district", "date"], as_index=False)[AQ_VARS].mean()
    seoul = aq.groupby("date", as_index=False)[AQ_VARS].mean()
    log.info(
        f"대기질 {len(files)}개 파일 → 서울 {aq['district'].nunique()}개 자치구, "
        f"{seoul['date'].min():%Y-%m-%d}~{seoul['date'].max():%Y-%m-%d}"
    )
    return by_district, seoul


def load_holidays(paths: RawPaths, years: list[int]) -> tuple[pd.DatetimeIndex, str]:
    f = paths.holidays / HOLIDAY_FILE
    if f.exists():
        h = pd.read_csv(f, parse_dates=["date"], encoding="utf-8-sig")
        h = h[h["is_holiday"].astype(int) == 1]
        src = ",".join(sorted(h["source"].astype(str).unique())) if "source" in h else "file"
        covered = set(h["date"].dt.year)
        if missing := [y for y in years if y not in covered]:
            log.warning(f"holidays.csv 에 {missing}년 공휴일 없음 → python -m data_provider.fetch_holidays --years {' '.join(map(str, missing))}")
        return pd.DatetimeIndex(h["date"].dt.normalize().unique()), src
    try:
        import holidays

        log.warning("holidays.csv 없음 → python `holidays` 패키지로 대체")
        return pd.DatetimeIndex(pd.to_datetime(list(holidays.KR(years=years).keys()))), "python-holidays"
    except ImportError:
        log.warning("공휴일 데이터 없음 → is_holiday 전부 0 (python -m data_provider.fetch_holidays 실행 권장)")
        return pd.DatetimeIndex([]), "none"


# =========================================================================== panel
def build_panel(
    rentals: pd.DataFrame,
    stations: pd.DataFrame,
    districts: list[str] | None,
    start: pd.Timestamp | None,
    end: pd.Timestamp | None,
    zero_fill: bool = ZERO_FILL_ABSENT,
) -> tuple[pd.DataFrame, dict]:
    """대여소별 [첫 대여 발생일, 최종 관측일] 구간을 하루 단위로 완전하게 채운 패널.

    - 15126639 는 '현재' 대여소 목록으로 과거 날짜까지 0을 채워 반환하므로, 첫 대여(>0) 이전 0은
      설치 전으로 보고 패널에서 뺀다. 한 번도 대여가 없는 대여소는 제외.
    - 서울 전체 응답에 해당 일자가 없으면(merge 에서 합계 0 일자 제거) '수집 공백일'(is_outage_day=1) → 타깃 결측
    - 일자 응답은 있는데 해당 대여소 행만 없으면 무대여로 보고 0 (zero_filled=1)
    - 연속 0건이 DORMANT_RUN_DAYS 이상이면 is_dormant=1 (폐쇄·정비 추정) → 분할에서 excluded
    """
    api_dates = pd.DatetimeIndex(rentals["date"].unique())  # 자치구 필터 전 서울 전체 기준
    r = rentals.merge(stations[["station_id", "district"]], on="station_id", how="left")
    unmapped = r.loc[r["district"].isna(), "station_id"].unique()
    if len(unmapped):
        log.warning(f"자치구 미상 대여소 {len(unmapped)}개(서울 외 주소·메타 누락) → 제외. 예: {list(unmapped[:5])}")
    if districts:
        r = r[r["district"].isin(districts)]
    if start is not None:
        r = r[r["date"] >= start]
    if end is not None:
        r = r[r["date"] <= end]
    if r.empty:
        raise SystemExit("필터 후 데이터가 없습니다. --districts / --start / --end 를 확인하세요.")

    g_start = start if start is not None else r["date"].min()
    g_end = end if end is not None else r["date"].max()
    outage = pd.date_range(g_start, g_end, freq="D").difference(api_dates)

    first_active = r[r["rental_count"] > 0].groupby("station_id")["date"].min()
    never_active = sorted(set(r["station_id"]) - set(first_active.index))
    if never_active:
        log.warning(f"기간 내 대여가 한 번도 없는 대여소 {len(never_active)}개 → 제외")
    span = pd.DataFrame({"min": first_active, "max": r.groupby("station_id")["date"].max().reindex(first_active.index)})
    n_preinstall = int((r["date"] < r["station_id"].map(first_active)).sum())
    panel = pd.concat(
        [pd.DataFrame({"station_id": sid, "date": pd.date_range(lo, hi, freq="D")}) for sid, (lo, hi) in span.iterrows()],
        ignore_index=True,
    )
    panel = panel.merge(r[["station_id", "date", "rental_count", "return_count"]], on=["station_id", "date"], how="left")
    panel["is_outage_day"] = panel["date"].isin(outage).astype(int)
    absent = panel["rental_count"].isna() & panel["is_outage_day"].eq(0)
    panel["zero_filled"] = absent.astype(int)
    if zero_fill:
        panel.loc[absent, ["rental_count", "return_count"]] = 0
    meta_cols = [c for c in stations.columns if c != "district"]
    panel = panel.merge(stations[meta_cols + ["district"]], on="station_id", how="left")
    panel["district_type"] = panel["district"].map(DISTRICT_TYPES).fillna("기타")
    panel = panel.sort_values(["station_id", "date"]).reset_index(drop=True)
    panel = flag_dormant(panel)
    info = {
        "date_range": [f"{g_start:%Y-%m-%d}", f"{g_end:%Y-%m-%d}"],
        "n_stations": int(panel["station_id"].nunique()),
        "stations_per_district": panel.groupby("district")["station_id"].nunique().to_dict(),
        "outage_days": [f"{d:%Y-%m-%d}" for d in outage],
        "zero_filled_share_pct": round(float(absent.mean() * 100), 2),
        "unmapped_station_ids": int(len(unmapped)),
        "never_active_stations": len(never_active),
        "preinstall_zero_rows_dropped": n_preinstall,
        "dormant_rule": f"연속 0건 {DORMANT_RUN_DAYS}일 이상",
        "dormant_rows_pct_by_district": (panel.groupby("district")["is_dormant"].mean() * 100).round(2).to_dict(),
        "zero_fill_absent": zero_fill,
    }
    log.info(
        f"패널 {len(panel):,}행 = {info['n_stations']}개 대여소 × 일자, 수집 공백일 {len(outage)}일, "
        f"설치 전 0 제거 {n_preinstall:,}행, 휴면 {panel['is_dormant'].mean():.1%}"
    )
    return panel, info


def flag_dormant(panel: pd.DataFrame, min_run: int = DORMANT_RUN_DAYS) -> pd.DataFrame:
    """대여소별 연속 0건 구간 길이를 계산해 min_run 이상이면 is_dormant=1 (결측일은 구간을 끊음).

    표본 선택 규칙(사후 정보 사용)이며 피처가 아니다.
    """
    z = panel[TARGET].eq(0)
    brk = z.ne(z.shift()) | panel["station_id"].ne(panel["station_id"].shift())
    run_len = z.groupby(brk.cumsum()).transform("sum")
    panel["is_dormant"] = (z & (run_len >= min_run)).astype(int)
    return panel


def add_lag_features(panel: pd.DataFrame) -> pd.DataFrame:
    """대여소별 시차·이동평균. 반드시 shift 후 rolling → 대상일 t 값이 들어가지 않는다."""
    panel = panel.sort_values(["station_id", "date"]).reset_index(drop=True)
    gaps = panel.groupby("station_id")["date"].diff().dropna()
    if not (gaps == pd.Timedelta(days=1)).all():
        raise AssertionError("패널 일자가 연속적이지 않음 → shift(k) ≠ k일 전")
    g = panel.groupby("station_id", sort=False)[TARGET]
    for k in LAGS:
        panel[f"lag_{k}"] = g.shift(k)
    prev = g.shift(1)
    for w in ROLLING_WINDOWS:
        mp = rolling_min_periods(w)
        panel[f"rolling_mean_{w}"] = prev.groupby(panel["station_id"], sort=False).transform(
            lambda s, w=w, mp=mp: s.rolling(w, min_periods=mp).mean()
        )
    return panel


def add_calendar(panel: pd.DataFrame, holiday_dates: pd.DatetimeIndex) -> pd.DataFrame:
    d = panel["date"]
    prev = d - pd.Timedelta(days=1)
    panel["weekday"] = d.dt.dayofweek
    panel["month"] = d.dt.month
    panel["is_weekend"] = (panel["weekday"] >= 5).astype(int)
    panel["is_holiday"] = d.isin(holiday_dates).astype(int)
    panel["is_offday"] = (panel["is_weekend"].astype(bool) | panel["is_holiday"].astype(bool)).astype(int)
    panel["is_offday_lag1"] = ((prev.dt.dayofweek >= 5) | prev.isin(holiday_dates)).astype(int)
    return panel


def _daily_index(panel: pd.DataFrame) -> pd.DatetimeIndex:
    lo = panel["date"].min() - pd.Timedelta(days=EXOG_LAG_DAYS + EXOG_FFILL_LIMIT + 1)
    return pd.date_range(lo, panel["date"].max(), freq="D", name="date")


def add_weather(panel: pd.DataFrame, weather: pd.DataFrame | None) -> tuple[pd.DataFrame, dict]:
    if weather is None:
        for v in WEATHER_VARS:
            panel[lagname(v)] = np.nan
        for v in EVAL_WEATHER:
            panel[f"eval_{v}"] = np.nan
        return panel, {"available": False}
    idx = _daily_index(panel)
    w = weather.set_index("date").reindex(idx)
    n_missing_days = int(w["temperature"].isna().sum())
    wf = w.copy()
    ff = [c for c in WEATHER_VARS if c not in NO_FFILL_WEATHER]
    wf[ff] = wf[ff].ffill(limit=EXOG_FFILL_LIMIT)  # 과거 값으로만 채움
    lagged = wf.shift(EXOG_LAG_DAYS)  # 연속 일자 인덱스 → t 행에 t-1 값
    lagged.columns = [lagname(c) for c in lagged.columns]
    panel = panel.merge(lagged, left_on="date", right_index=True, how="left")
    ev = w[EVAL_WEATHER].add_prefix("eval_")
    panel = panel.merge(ev, left_on="date", right_index=True, how="left")
    return panel, {"available": True, "missing_days_in_range_before_ffill": n_missing_days}


def add_airquality(
    panel: pd.DataFrame, aq_district: pd.DataFrame | None, aq_seoul: pd.DataFrame | None
) -> tuple[pd.DataFrame, dict]:
    if aq_district is None:
        for v in AQ_VARS:
            panel[lagname(v)] = np.nan
        return panel, {"available": False}
    idx = _daily_index(panel)
    dists = sorted(panel["district"].dropna().unique())
    full = pd.MultiIndex.from_product([dists, idx], names=["district", "date"])
    ad = aq_district.set_index(["district", "date"])[AQ_VARS].reindex(full)
    ad = ad.groupby(level="district").ffill(limit=EXOG_FFILL_LIMIT)
    ad = ad.groupby(level="district").shift(EXOG_LAG_DAYS)
    ad.columns = [lagname(c) for c in ad.columns]
    panel = panel.merge(ad, left_on=["district", "date"], right_index=True, how="left")

    se = aq_seoul.set_index("date")[AQ_VARS].reindex(idx).ffill(limit=EXOG_FFILL_LIMIT).shift(EXOG_LAG_DAYS)
    fallback = {}
    for v in AQ_VARS:
        c = lagname(v)
        na = panel[c].isna()
        panel.loc[na, c] = panel.loc[na, "date"].map(se[v])
        fallback[c] = round(float(na.mean() * 100), 2)
    return panel, {"available": True, "seoul_mean_fallback_pct": fallback}


def assign_split(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """모든 대여소 공통 날짜 기준 시간순 70/15/15 분할. warm-up·타깃 결측·휴면 행은 excluded."""
    warm_end = panel["date"].min() + pd.Timedelta(days=WARMUP_DAYS - 1)
    panel["is_warmup"] = (panel["date"] <= warm_end).astype(int)
    eligible = panel[TARGET].notna() & panel["is_warmup"].eq(0) & panel["is_dormant"].eq(0)
    dates = np.sort(panel.loc[eligible, "date"].unique())
    n = len(dates)
    if n < 30:
        raise SystemExit(f"분할 가능한 날짜가 {n}일뿐입니다. 수집 기간을 늘리세요.")
    r_tr, r_va, _ = SPLIT_RATIOS
    train_end = pd.Timestamp(dates[int(round(n * r_tr)) - 1])
    val_end = pd.Timestamp(dates[int(round(n * (r_tr + r_va))) - 1])
    panel["split"] = np.select(
        [~eligible, panel["date"] <= train_end, panel["date"] <= val_end], ["excluded", "train", "val"], "test"
    )
    info = {
        "warmup_until": f"{warm_end:%Y-%m-%d}",
        "train": [f"{pd.Timestamp(dates[0]):%Y-%m-%d}", f"{train_end:%Y-%m-%d}"],
        "val": [f"{train_end + pd.Timedelta(days=1):%Y-%m-%d}", f"{val_end:%Y-%m-%d}"],
        "test": [f"{val_end + pd.Timedelta(days=1):%Y-%m-%d}", f"{pd.Timestamp(dates[-1]):%Y-%m-%d}"],
        "n_dates": int(n),
        "rows": panel["split"].value_counts().to_dict(),
        "ratios": SPLIT_RATIOS,
    }
    log.info(f"시간순 분할: train {info['train']}, val {info['val']}, test {info['test']}")
    return panel, info


def add_baseline(panel: pd.DataFrame) -> pd.DataFrame:
    """Baseline = lag_7. 결측 시 train 구간 (대여소×요일) 평균 → 대여소 평균 → 전체 평균 순으로 대체."""
    tr = panel[panel["split"] == "train"]
    sd = tr.groupby(["station_id", "weekday"])[TARGET].mean().rename("_sd")
    sm = tr.groupby("station_id")[TARGET].mean().rename("_sm")
    gm = float(tr[TARGET].mean())
    panel = panel.merge(sd, on=["station_id", "weekday"], how="left").merge(sm, on="station_id", how="left")
    pred = panel["lag_7"].copy()
    src = pd.Series(np.where(pred.notna(), "lag_7", ""), index=panel.index, dtype=object)
    for col, name in (("_sd", "train_station_weekday_mean"), ("_sm", "train_station_mean")):
        m = pred.isna() & panel[col].notna()
        pred[m], src[m] = panel.loc[m, col], name
    m = pred.isna()
    pred[m], src[m] = gm, "train_global_mean"
    panel["baseline_pred"] = pred
    panel["baseline_source"] = src
    return panel.drop(columns=["_sd", "_sm"])


# =========================================================================== features / checks
def build_feature_sets(panel: pd.DataFrame) -> dict:
    def usable(cols: list[str]) -> list[str]:
        return [c for c in cols if c in panel and panel[c].notna().any()]

    meta_num = usable(["lat", "lon", "rack_count"])
    lag = [f"lag_{k}" for k in LAGS] + [f"rolling_mean_{w}" for w in ROLLING_WINDOWS]
    weather = usable([lagname(v) for v in WEATHER_VARS])
    aq = usable([lagname(v) for v in AQ_VARS])
    set_a = CALENDAR_FEATURES + CATEGORICAL_FEATURES + meta_num + lag
    dropped = sorted({lagname(v) for v in WEATHER_VARS + AQ_VARS} - set(weather) - set(aq))
    if dropped:
        log.warning(f"전부 결측이라 피처 목록에서 제외: {dropped}")
    return {
        "target": TARGET,
        "baseline_col": "baseline_pred",
        "categorical": CATEGORICAL_FEATURES,
        "id_cols": ["station_id", "date", "district", "district_type", "split"],
        "eval_only": [c for c in panel.columns if c.startswith("eval_")],
        "groups": {"calendar": CALENDAR_FEATURES, "meta": CATEGORICAL_FEATURES + meta_num, "lag": lag, "weather": weather, "airquality": aq},
        "set_A": set_a,
        "set_B": set_a + weather,
        "set_C": set_a + weather + aq,
        "dropped_all_nan": dropped,
    }


def check_no_leakage(panel: pd.DataFrame, weather: pd.DataFrame | None, fs: dict, n: int = 3000) -> dict:
    """표본 행으로 시차 정의를 재계산해 대상일 t 값이 피처에 섞이지 않았음을 검증 (실패 시 AssertionError)."""
    y = panel.set_index(["station_id", "date"])[TARGET]
    s = panel.sample(min(n, len(panel)), random_state=RANDOM_STATE)
    checks = {}
    for k in LAGS:
        exp = y.reindex(pd.MultiIndex.from_arrays([s["station_id"], s["date"] - pd.Timedelta(days=k)])).to_numpy()
        ok = np.allclose(np.nan_to_num(exp, nan=-1.0), np.nan_to_num(s[f"lag_{k}"].to_numpy(dtype=float), nan=-1.0))
        assert ok, f"lag_{k} 가 y[t-{k}] 와 불일치"
        checks[f"lag_{k}"] = "ok"
    for w in ROLLING_WINDOWS:
        mp = rolling_min_periods(w)
        for row in s.head(300).itertuples():
            days = pd.date_range(row.date - pd.Timedelta(days=w), row.date - pd.Timedelta(days=1), freq="D")
            vals = y.reindex(pd.MultiIndex.from_arrays([[row.station_id] * w, days])).dropna()
            exp = vals.mean() if len(vals) >= mp else np.nan
            got = getattr(row, f"rolling_mean_{w}")
            assert (np.isnan(exp) and np.isnan(got)) or np.isclose(exp, got), f"rolling_mean_{w} 에 t 당일 값 포함 의심"
        checks[f"rolling_mean_{w}"] = "ok (window = t-w .. t-1)"
    if weather is not None:
        wt = weather.set_index("date")["temperature"]
        prev_t = s["date"] - pd.Timedelta(days=EXOG_LAG_DAYS)
        raw_prev = prev_t.map(wt)
        m = raw_prev.notna()
        assert np.allclose(raw_prev[m], s.loc[m, lagname("temperature")]), "기상 lag 가 t-1 관측값과 불일치"
        checks["weather_lag"] = f"ok (t-{EXOG_LAG_DAYS})"
    for name in ("set_A", "set_B", "set_C"):
        bad = [c for c in fs[name] if c == TARGET or c.startswith("eval_") or c == "return_count"]
        assert not bad, f"{name} 에 금지 컬럼 포함: {bad}"
    split_max = panel[panel["split"] != "excluded"].groupby("split")["date"].agg(["min", "max"])
    assert split_max.loc["train", "max"] < split_max.loc["val", "min"] <= split_max.loc["val", "max"] < split_max.loc["test", "min"]
    checks["split_order"] = "ok (train < val < test)"
    log.info(f"누수 검증 통과: {checks}")
    return checks


def quality_report(model: pd.DataFrame, fs: dict) -> pd.DataFrame:
    cols = [TARGET, "baseline_pred", *fs["set_C"], *fs["eval_only"]]
    cols = list(dict.fromkeys(c for c in cols if c in model))
    rows = []
    for c in cols:
        r = {"column": c, "missing_pct_all": round(float(model[c].isna().mean() * 100), 2)}
        for sp in ("train", "val", "test"):
            r[f"missing_pct_{sp}"] = round(float(model.loc[model["split"] == sp, c].isna().mean() * 100), 2)
        rows.append(r)
    return pd.DataFrame(rows)


# =========================================================================== main
def run(
    raw_root: Path,
    out_dir: Path,
    table_dir: Path,
    districts: list[str] | None,
    start: str | None,
    end: str | None,
    zero_fill: bool,
    write_csv: bool,
) -> dict:
    paths = RawPaths(raw_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    rentals = load_rentals(paths)
    stations = load_stations(paths)
    weather = load_weather(paths)
    aq_d, aq_s = load_airquality(paths, out_dir / "_cache")

    panel, build_info = build_panel(
        rentals,
        stations,
        districts,
        pd.Timestamp(start) if start else None,
        pd.Timestamp(end) if end else None,
        zero_fill,
    )
    years = list(range(panel["date"].min().year, panel["date"].max().year + 1))
    holiday_dates, holiday_src = load_holidays(paths, years)

    panel = add_lag_features(panel)
    panel = add_calendar(panel, holiday_dates)
    panel, weather_info = add_weather(panel, weather)
    panel, aq_info = add_airquality(panel, aq_d, aq_s)
    panel, split_info = assign_split(panel)
    panel = add_baseline(panel)
    fs = build_feature_sets(panel)
    leak = check_no_leakage(panel, weather, fs)

    front = ["station_id", "date", "district", "district_type", "split", TARGET, "baseline_pred", "baseline_source"]
    panel = panel[front + [c for c in panel.columns if c not in front]]
    model = panel[panel["split"].isin(["train", "val", "test"])].reset_index(drop=True)

    panel.to_parquet(out_dir / "panel_full.parquet", index=False)
    model.to_parquet(out_dir / "model_table.parquet", index=False)
    if write_csv:
        model.to_csv(out_dir / "model_table.csv", index=False, encoding="utf-8-sig")
    save_json(fs, out_dir / "feature_sets.json")
    save_json(split_info, out_dir / "split_info.json")

    q = quality_report(model, fs)
    q.to_csv(table_dir / "data_quality_missing.csv", index=False, encoding="utf-8-sig")
    summary = {
        "districts": districts or "all",
        "panel": build_info,
        "split": split_info,
        "holiday_source": holiday_src,
        "n_holidays_in_range": int(panel["is_holiday"].groupby(panel["date"]).first().sum()),
        "weather": weather_info,
        "airquality": aq_info,
        "leakage_checks": leak,
        "rows_model_table": len(model),
        "target_describe_by_split": model.groupby("split")[TARGET].describe().round(2).to_dict("index"),
        "rows_by_split_district": model.groupby(["split", "district"]).size().unstack(fill_value=0).to_dict("index"),
        "feature_counts": {k: len(fs[k]) for k in ("set_A", "set_B", "set_C")},
    }
    save_json(summary, table_dir / "data_quality_summary.json")
    log.info(
        f"완료: model_table {len(model):,}행 | 피처 수 A/B/C = "
        f"{summary['feature_counts']} → {out_dir}"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="따릉이 패널 병합·피처 생성 (누수 방지)")
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    p.add_argument("--out-dir", type=Path, default=PROCESSED_DIR)
    p.add_argument("--table-dir", type=Path, default=TABLE_DIR)
    p.add_argument("--districts", nargs="+", default=TARGET_DISTRICTS, help="대상 자치구 (all = 서울 전체)")
    p.add_argument("--start", default=ANALYSIS_START, help=f"분석 시작일 (기본 {ANALYSIS_START})")
    p.add_argument("--end", default=ANALYSIS_END, help=f"분석 종료일 (기본 {ANALYSIS_END})")
    p.add_argument("--no-zero-fill", action="store_true", help="응답에 없는 대여소-일자를 0 대신 결측으로 둠")
    p.add_argument("--csv", action="store_true", help="model_table.csv 도 저장 (엑셀 확인용)")
    a = p.parse_args(argv)
    districts = None if [d.lower() for d in a.districts] == ["all"] else a.districts
    run(a.raw_dir, a.out_dir, a.table_dir, districts, a.start, a.end, not a.no_zero_fill, a.csv)
    return 0


if __name__ == "__main__":
    sys.exit(main())
