"""서울 따릉이 대여소별 일별 대여·반납 건수 수집기 (data.go.kr 15126639).

API 구조 (포털 Swagger 기준, 2026-11 확인)
  Base : https://apis.data.go.kr/B551982/pbdo_v2
  /inf_101_00010001_v2  대여소 정보        rntstnId, rntstnNm, roadNmAddr, lotnoAddr, lat, lot ...
  /inf_101_00010002_v2  대여가능 현황      실시간 스냅샷(bcyclTpkctNocs) → 타깃으로 쓰지 않음
  /inf_101_00010003_v2  대여/반납 현황     crtrYmd(대여집계일자), rntstnId, rntNocs(대여), rtnNocs(반납)
                                         필수: fromCrtrYmd, toCrtrYmd (YYYYMMDD)
  지자체 필터(lcgvmnInstCd)만 있고 자치구·대여소 필터는 없으므로, 서울 전체를 받아
  원천(raw)으로 보존하고 자치구 선택은 preprocess 단계에서 한다(재수집 없이 범위 변경 가능).

실측 응답 특성 (2026-11-29 validate)
  * numOfRows 최대 1000 (5000 이상 → K10 INVALID_REQUEST_PARAMETER_ERROR)
  * 정렬: 일자 → 대여소ID(문자열) 순. 어떤 날짜든 '현재' 대여소 3,249개 격자를 0 포함으로 반환
    → totalCount 는 항상 같으므로 제공 여부는 '서울 합계 > 0' 으로 판별해야 함
  * 최근 2~3일은 합계 0(집계 지연). 과거에도 합계 0인 구간이 있어 scan 으로 지도를 먼저 그린다.

사용법 (프로젝트 루트에서)
  python -m data_provider.fetch_bike_data validate                  # 응답 구조·집계 단위·결측 점검
  python -m data_provider.fetch_bike_data scan --step-days 7        # 날짜별 실제 데이터 유무 지도 (구간 선택용)
  python -m data_provider.fetch_bike_data stations                  # 대여소 메타데이터 저장
  python -m data_provider.fetch_bike_data collect --start 2025-01-01 --end 2026-10-31
  python -m data_provider.fetch_bike_data status                    # 진행 현황 (API 호출 없음)
  python -m data_provider.fetch_bike_data merge                     # 페이지 체크포인트 → seoul_rental_daily.csv
"""
from __future__ import annotations

import argparse
import math
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from utils.config import (
    AVAILABILITY_SCAN_START,
    BIKE_API_BASE,
    BIKE_SUBDIR,
    DEFAULT_DAILY_CALL_LIMIT,
    DEFAULT_PAGE_SIZE,
    KST,
    LAG_GUARD_DAYS,
    MAX_PAGE_SIZE,
    OP_REALTIME,
    OP_RENTAL_RETURN,
    OP_STATION_INFO,
    RAW_DIR,
    RENTAL_FILE,
    SEOUL_LCGVMN_CD,
    STATIONS_FILE,
    TABLE_DIR,
    TARGET_DISTRICTS,
)
from data_provider.datagokr import (
    ApiError,
    AuthError,
    CallBudget,
    DataGoKrClient,
    QuotaExceededError,
    load_service_key,
)
from utils.tools import get_logger, load_json, rel_path, save_json

log = get_logger("fetch_bike", "fetch_bike_data.log")

RESPONSE_TYPE = "JSON"

RENTAL_FIELD_MAP = {
    "rntstnId": "station_id",
    "rntstnNm": "station_name",
    "crtrYmd": "date",
    "rntNocs": "rental_count",
    "rtnNocs": "return_count",
    "lcgvmnInstCd": "lcgvmn_inst_cd",
}
STATION_FIELD_MAP = {
    "rntstnId": "station_id",
    "rntstnNm": "station_name",
    "roadNmAddr": "road_addr",
    "lotnoAddr": "lot_addr",
    "lat": "lat",
    "lot": "lon",
    "rntstnFcltTypeNm": "facility_type",
    "operBgngHrCn": "oper_start",
    "operEndHrCn": "oper_end",
    "rntstnOperDayoffDayCn": "dayoff",
    "rntFeeTypeNm": "fee_type",
    "bcyclDataCrtrYmd": "data_ref_date",
    "lcgvmnInstCd": "lcgvmn_inst_cd",
}

GU_RE = re.compile(r"서울(?:특별)?시\s+(\S+?구)(?=\s|$)")
GU_FALLBACK_RE = re.compile(r"(\S+?구)(?=\s|$)")
STATION_NO_RE = re.compile(r"^\s*(\d+)\s*[.\-)]")


# =========================================================================== paths
@dataclass(frozen=True)
class BikePaths:
    root: Path

    @property
    def stations_csv(self) -> Path:
        return self.root / STATIONS_FILE

    @property
    def rental_csv(self) -> Path:
        return self.root / RENTAL_FILE

    @property
    def pages_dir(self) -> Path:
        return self.root / "rental_pages"

    @property
    def state_json(self) -> Path:
        return self.root / "_collect_state.json"

    @property
    def budget_json(self) -> Path:
        return self.root / "_call_budget.json"

    @property
    def probe_dir(self) -> Path:
        return self.root / "probe"


# =========================================================================== helpers
def parse_date(s: str) -> date:
    s = re.sub(r"\D", "", s)
    return datetime.strptime(s, "%Y%m%d").date()


def ymd(d: date) -> str:
    return d.strftime("%Y%m%d")


def today_kst() -> date:
    return datetime.now(KST).date()


def now_iso() -> str:
    return datetime.now(KST).isoformat(timespec="seconds")


def parse_district(*addrs: Any) -> str | None:
    for a in addrs:
        if not isinstance(a, str) or not a.strip():
            continue
        m = GU_RE.search(a) or GU_FALLBACK_RE.search(a)
        if m:
            return m.group(1)
    return None


def parse_station_no(name: Any) -> str | None:
    if not isinstance(name, str):
        return None
    m = STATION_NO_RE.match(name)
    return m.group(1) if m else None


def stations_to_frame(items: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(items)
    if df.empty:
        return df
    df = df.rename(columns=STATION_FIELD_MAP)
    df = df.replace({"": pd.NA})
    none = pd.Series([None] * len(df), index=df.index)
    df["district"] = [
        parse_district(r, l) for r, l in zip(df.get("road_addr", none), df.get("lot_addr", none))
    ]
    df["station_no"] = df["station_name"].map(parse_station_no)
    for c in ("lat", "lon"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.drop_duplicates("station_id", keep="last")
    front = ["station_id", "station_no", "station_name", "district", "lat", "lon"]
    return df[[c for c in front if c in df] + [c for c in df.columns if c not in front]]


def rentals_to_frame(items: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(items)
    if df.empty:
        return pd.DataFrame(columns=list(RENTAL_FIELD_MAP.values()))
    missing = [c for c in RENTAL_FIELD_MAP if c not in df.columns]
    if missing:
        log.warning(f"대여/반납 응답에 예상 필드 누락: {missing} (응답 필드: {sorted(df.columns)})")
    df = df.rename(columns=RENTAL_FIELD_MAP)
    digits = df["date"].astype(str).str.replace(r"\D", "", regex=True).str[:8]
    df["date"] = pd.to_datetime(digits, format="%Y%m%d", errors="coerce")
    for c in ("rental_count", "return_count"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    keep = [c for c in RENTAL_FIELD_MAP.values() if c in df.columns]
    return df[keep]


def missing_rate(df: pd.DataFrame) -> dict[str, float]:
    """빈 문자열·공백도 결측으로 보고 컬럼별 결측률(%)을 계산."""
    if df.empty:
        return {}
    blank = df.astype("string").apply(lambda s: s.str.strip().eq("").fillna(True))
    return {c: round(float(blank[c].mean() * 100), 2) for c in df.columns}


def fetch_all_pages(
    client: DataGoKrClient, operation: str, params: dict[str, Any], page_size: int
) -> tuple[list[dict[str, Any]], int, int, int]:
    """체크포인트 없이 전체 페이지 수집 (검증·대여소 목록용).

    반환: (items, totalCount, 첫 페이지 건수, 유효 페이지 크기)
    """
    items: list[dict[str, Any]] = []
    page_no, total, first_len, ps = 1, 0, 0, page_size
    while True:
        page = client.get(operation, {**params, "pageNo": page_no, "numOfRows": ps, "type": RESPONSE_TYPE})
        if page_no == 1:
            total, first_len = page.total_count, len(page.items)
            if total and 0 < first_len < min(total, ps):
                log.warning(f"서버가 numOfRows={ps} 요청을 {first_len}건으로 제한 → 페이지 크기 {first_len}로 전환")
                ps = first_len
        items.extend(page.items)
        if not page.items or len(items) >= total or page_no >= math.ceil(total / ps):
            break
        page_no += 1
    return items, total, first_len, ps


# =========================================================================== stations
def fetch_stations(client: DataGoKrClient, paths: BikePaths, page_size: int) -> tuple[pd.DataFrame, dict]:
    items, total, _, _ = fetch_all_pages(client, OP_STATION_INFO, {"lcgvmnInstCd": SEOUL_LCGVMN_CD}, page_size)
    raw = pd.DataFrame(items)
    st = stations_to_frame(items)
    paths.root.mkdir(parents=True, exist_ok=True)
    st.to_csv(paths.stations_csv, index=False, encoding="utf-8-sig")
    info = {
        "fields": sorted(raw.columns.tolist()),
        "total_count": total,
        "n_rows": len(raw),
        "n_unique_station_id": int(st["station_id"].nunique()) if not st.empty else 0,
        "lcgvmn_inst_cd_values": raw.get("lcgvmnInstCd", pd.Series(dtype=str)).value_counts().to_dict(),
        "missing_rate_pct": missing_rate(raw),
        "district_parse_fail": int(st["district"].isna().sum()) if not st.empty else 0,
        "district_counts": st["district"].value_counts().to_dict() if not st.empty else {},
        "target_district_counts": {d: int((st["district"] == d).sum()) for d in TARGET_DISTRICTS}
        if not st.empty
        else {},
        "sample": st.head(3).astype(str).to_dict("records"),
        "saved_to": rel_path(paths.stations_csv),
    }
    log.info(f"대여소 {len(st):,}개 저장 → {paths.stations_csv}")
    return st, info


# =========================================================================== validate
def probe_day(client: DataGoKrClient, d: date) -> dict:
    """하루치 첫 페이지(대여소 1,000개) 대여 합계로 실제 데이터 유무를 판별 (호출 1회).

    이 API 는 데이터가 없는 날도 대여소 격자를 0으로 채워 반환하므로 totalCount 로는 판별할 수 없다.
    """
    try:
        page = client.get(
            OP_RENTAL_RETURN,
            {
                "lcgvmnInstCd": SEOUL_LCGVMN_CD,
                "fromCrtrYmd": ymd(d),
                "toCrtrYmd": ymd(d),
                "pageNo": 1,
                "numOfRows": MAX_PAGE_SIZE,
                "type": RESPONSE_TYPE,
            },
        )
    except (AuthError, QuotaExceededError):
        raise
    except ApiError as e:
        log.warning(f"{d} 조회 실패: {e}")
        return {"date": d.isoformat(), "total_count": -1, "first_page_sum": -1, "has_data": None}
    s = pd.to_numeric(pd.Series([it.get("rntNocs") for it in page.items], dtype=object), errors="coerce").sum()
    return {"date": d.isoformat(), "total_count": page.total_count, "first_page_sum": int(s), "has_data": bool(s > 0)}


def _find_switch(client: DataGoKrClient, lo: date, hi: date, lo_has: bool, cache: dict[date, dict]) -> date:
    """lo(상태 lo_has) ~ hi(반대 상태) 사이에서 상태가 처음 바뀌는 날짜 (이분 탐색, 구간 내 전환 1회 가정)."""
    while (hi - lo).days > 1:
        mid = lo + timedelta(days=(hi - lo).days // 2)
        if mid not in cache:
            cache[mid] = probe_day(client, mid)
        if cache[mid]["has_data"] == lo_has:
            lo = mid
        else:
            hi = mid
    return hi


def scan_availability(
    client: DataGoKrClient, start: date, end: date, step_days: int, refine: bool, out_csv: Path
) -> dict:
    """step_days 간격 표본으로 데이터 유무를 보고, 상태가 바뀌는 구간은 이분 탐색으로 경계 날짜를 찾는다."""
    samples = [start + timedelta(days=k) for k in range(0, (end - start).days + 1, step_days)]
    if samples[-1] != end:
        samples.append(end)
    log.info(f"가용성 스캔 {start} ~ {end}: 표본 {len(samples)}일 (간격 {step_days}일, 경계 정밀화={refine})")
    cache: dict[date, dict] = {}
    for i, d in enumerate(samples, 1):
        cache[d] = probe_day(client, d)
        if i % 50 == 0:
            log.info(f"  {i}/{len(samples)} 표본 완료")

    blocks: list[list[date]] = []
    cur_start: date | None = None
    prev: date | None = None
    for d in samples:
        h = cache[d]["has_data"]
        if h is None:
            continue
        if h and cur_start is None:
            cur_start = _find_switch(client, prev, d, False, cache) if (refine and prev) else d
        elif not h and cur_start is not None:
            last = (_find_switch(client, prev, d, True, cache) - timedelta(days=1)) if refine else prev
            blocks.append([cur_start, last])
            cur_start = None
        prev = d
    if cur_start is not None:
        blocks.append([cur_start, prev])

    probed = pd.DataFrame(list(cache.values()))
    if out_csv.exists():
        probed = pd.concat([pd.read_csv(out_csv, encoding="utf-8-sig"), probed]).drop_duplicates("date", keep="last")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    probed.sort_values("date").to_csv(out_csv, index=False, encoding="utf-8-sig")
    info = {
        "range": [start.isoformat(), end.isoformat()],
        "step_days": step_days,
        "refined": refine,
        "probed_dates": len(cache),
        "blocks": [{"start": a.isoformat(), "end": b.isoformat(), "n_days": (b - a).days + 1} for a, b in blocks],
        "note": "블록 내부의 짧은 공백(< 간격)은 표본에 안 잡힐 수 있음 → merge 단계에서 합계 0 일자를 다시 점검",
        "saved_to": rel_path(out_csv),
    }
    return info


def print_blocks(info: dict) -> None:
    print("\n데이터가 있는 연속 구간" + (" (경계 정밀화됨)" if info["refined"] else f" (±{info['step_days']}일 오차)"))
    for b in info["blocks"]:
        print(f"  {b['start']} ~ {b['end']}  ({b['n_days']}일)")
    if not info["blocks"]:
        print("  (없음)")
    print(f"표본 결과: {info['saved_to']}")


def validate(client: DataGoKrClient, paths: BikePaths, args: argparse.Namespace) -> dict:
    report: dict[str, Any] = {"generated_at": now_iso(), "api_base": BIKE_API_BASE}

    log.info("[1/5] 대여소 정보 조회 (서울 전체)")
    st, report["station_info"] = fetch_stations(client, paths, args.page_size)

    end = parse_date(args.probe_end) if args.probe_end else today_kst() - timedelta(days=2)
    start = end - timedelta(days=args.probe_days - 1)
    log.info(f"[2/5] 대여/반납 현황 시험 조회 {start} ~ {end}")
    items, total, first_len, eff_ps = fetch_all_pages(
        client,
        OP_RENTAL_RETURN,
        {"lcgvmnInstCd": SEOUL_LCGVMN_CD, "fromCrtrYmd": ymd(start), "toCrtrYmd": ymd(end)},
        args.page_size,
    )
    raw = pd.DataFrame(items)
    df = rentals_to_frame(items)
    paths.probe_dir.mkdir(parents=True, exist_ok=True)
    probe_csv = paths.probe_dir / f"rental_probe_{ymd(start)}_{ymd(end)}.csv"
    raw.to_csv(probe_csv, index=False, encoding="utf-8-sig")

    rp: dict[str, Any] = {"window": [start.isoformat(), end.isoformat()], "total_count": total, "n_rows": len(raw)}
    if not raw.empty:
        rp["fields"] = sorted(raw.columns.tolist())
        time_fields = [c for c in raw.columns if re.search(r"(hr|hour|tm|time|hh)", c, re.I)]
        crtr_len = raw["crtrYmd"].astype(str).str.len().value_counts().to_dict() if "crtrYmd" in raw else {}
        rp["time_like_fields"] = time_fields
        rp["crtrYmd_length_counts"] = {str(k): int(v) for k, v in crtr_len.items()}
        rp["granularity"] = "daily" if not time_fields and set(crtr_len) == {8} else "CHECK_MANUALLY"
        per_date = (
            df.groupby(df["date"].dt.date)
            .agg(
                n_rows=("station_id", "size"),
                n_stations=("station_id", "nunique"),
                rental_sum=("rental_count", "sum"),
                zero_share_pct=("rental_count", lambda s: round(float((s == 0).mean() * 100), 2)),
            )
            .reset_index()
        )
        rp["per_date"] = per_date.astype(str).to_dict("records")
        rp["dates_returned"] = sorted(per_date["date"].astype(str))
        rp["zero_total_dates"] = sorted(per_date.loc[per_date["rental_sum"] == 0, "date"].astype(str))
        rp["n_unique_station_id"] = int(df["station_id"].nunique())
        rp["duplicate_station_date_rows"] = int(df.duplicated(["station_id", "date"]).sum())
        rp["missing_rate_pct"] = missing_rate(raw)
        rp["non_numeric_rntNocs"] = int(df["rental_count"].isna().sum())
        rp["zero_share_pct"] = round(float((df["rental_count"] == 0).mean() * 100), 2)
        rp["rental_count_describe"] = df["rental_count"].describe().round(2).to_dict()
        if not st.empty:
            st_ids, rt_ids = set(st["station_id"]), set(df["station_id"])
            rp["station_master_coverage_pct"] = round(len(st_ids & rt_ids) / max(len(st_ids), 1) * 100, 2)
            rp["rental_ids_not_in_master"] = len(rt_ids - st_ids)
            joined = df.merge(st[["station_id", "district"]], on="station_id", how="left")
            rp["target_district_station_counts"] = {
                d: int(joined.loc[joined["district"] == d, "station_id"].nunique()) for d in TARGET_DISTRICTS
            }
        rp["sample"] = raw.head(3).astype(str).to_dict("records")
    rp["saved_to"] = rel_path(probe_csv)
    report["rental_probe"] = rp

    report["page_size"] = {
        "requested": args.page_size,
        "first_page_len": first_len,
        "capped_by_server": bool(total and first_len < min(total, args.page_size)),
        "effective": eff_ps,
    }

    if args.skip_coverage:
        log.info("[3/5] 제공 기간 탐색 생략 (--skip-coverage)")
    else:
        log.info("[3/5] 제공 기간 탐색 (30일 간격 표본 + 최근 10일, 서울 합계>0 기준)")
        today = today_kst()
        cov = scan_availability(
            client,
            parse_date(AVAILABILITY_SCAN_START),
            today - timedelta(days=1),
            30,
            False,
            TABLE_DIR / "api_availability.csv",
        )
        recent = [probe_day(client, today - timedelta(days=k)) for k in range(10, 0, -1)]
        latest = max((r["date"] for r in recent if r["has_data"]), default=None)
        cov.update(
            {
                "recent_days": recent,
                "latest_available": latest,
                "lag_days": (today - date.fromisoformat(latest)).days if latest else None,
            }
        )
        report["coverage_probe"] = cov

    log.info("[4/5] 실시간 대여가능 현황 필드 확인 (참고용)")
    try:
        rt = client.get(
            OP_REALTIME, {"lcgvmnInstCd": SEOUL_LCGVMN_CD, "pageNo": 1, "numOfRows": 3, "type": RESPONSE_TYPE}
        )
        report["realtime_probe"] = {
            "fields": sorted(rt.items[0].keys()) if rt.items else [],
            "total_count": rt.total_count,
            "sample": rt.items[:2],
            "note": "현재 시점 스냅샷이므로 과거 이력이 없음 → 타깃·피처로 사용하지 않음",
        }
    except (AuthError, QuotaExceededError):
        raise
    except ApiError as e:
        report["realtime_probe"] = {"error": str(e)}

    log.info("[5/5] 전체 수집 비용 추정")
    per_day = None
    if not raw.empty:
        per_day = float(pd.DataFrame(rp["per_date"])["n_rows"].astype(int).median())
    cov = report.get("coverage_probe", {})
    est: dict[str, Any] = {"rows_per_day_median": per_day, "effective_page_size": eff_ps}
    if per_day and cov.get("blocks"):
        longest = max(cov["blocks"], key=lambda b: b["n_days"])
        n_days = longest["n_days"]
        est.update(
            {
                "longest_block": [longest["start"], longest["end"]],
                "n_days": n_days,
                "estimated_calls": math.ceil(n_days * per_day / eff_ps),
                "estimated_days_at_limit": math.ceil(math.ceil(n_days * per_day / eff_ps) / args.daily_limit),
            }
        )
    if per_day:
        est["calls_per_365_days"] = math.ceil(365 * per_day / eff_ps)
    report["collection_estimate"] = est
    report["calls_used_in_validate"] = client.n_calls

    out = TABLE_DIR / "api_validation_report.json"
    save_json(report, out)
    print_validation_summary(report, out)
    return report


def print_validation_summary(r: dict, out: Path) -> None:
    si, rp, ps = r.get("station_info", {}), r.get("rental_probe", {}), r.get("page_size", {})
    cov, est = r.get("coverage_probe", {}), r.get("collection_estimate", {})
    lines = [
        "",
        "=" * 72,
        " API 검증 요약 (15126639 전국 공영자전거 · 서울 1100000000)",
        "=" * 72,
        f" 대여소 정보   : totalCount={si.get('total_count')}  고유ID={si.get('n_unique_station_id')}"
        f"  자치구 파싱 실패={si.get('district_parse_fail')}",
        f"   지자체코드 분포 : {si.get('lcgvmn_inst_cd_values')}",
        f"   대상 자치구 대여소 수 : {si.get('target_district_counts')}",
        f" 대여/반납 조회 : {rp.get('window')}  rows={rp.get('n_rows')}  집계단위={rp.get('granularity')}",
        f"   응답 필드     : {rp.get('fields')}",
        f"   반환 일자     : {rp.get('dates_returned')}",
        f"   서울 합계 0인 일자(미집계/미제공) : {rp.get('zero_total_dates')}",
        f"   0건 행 비율   : {rp.get('zero_share_pct')}%  (합계 0인 일자 포함)",
        f"   (대여소,일자) 중복 : {rp.get('duplicate_station_date_rows')}  숫자변환 실패 : {rp.get('non_numeric_rntNocs')}",
        f"   결측률(%)     : {rp.get('missing_rate_pct')}",
        f"   마스터 대비 커버리지 : {rp.get('station_master_coverage_pct')}%"
        f"  마스터에 없는 ID : {rp.get('rental_ids_not_in_master')}",
        f"   대상 자치구 응답 대여소 수 : {rp.get('target_district_station_counts')}",
        f" 페이지 크기   : 요청 {ps.get('requested')} → 유효 {ps.get('effective')}"
        f" (서버 제한 {'있음' if ps.get('capped_by_server') else '없음'})",
    ]
    if cov:
        blocks = ", ".join(f"{b['start']}~{b['end']}" for b in cov.get("blocks", [])) or "없음"
        lines += [
            f" 데이터 있는 구간(30일 간격 표본, ±30일 오차) : {blocks}",
            f"   최신 집계일 : {cov.get('latest_available')} (지연 {cov.get('lag_days')}일)"
            "  → 정밀 지도는 scan --step-days 7",
        ]
    lines += [
        f" 수집 비용 추정 : 일평균 {est.get('rows_per_day_median')}행, 1년치 ≈ {est.get('calls_per_365_days')}회 호출",
        f"   가장 긴 구간 {est.get('longest_block')} ≈ {est.get('estimated_calls')}회"
        f" (일일 한도 기준 {est.get('estimated_days_at_limit')}일)",
        f" 이번 검증 호출 수 : {r.get('calls_used_in_validate')}",
        f" 상세 리포트   : {out}",
        "=" * 72,
    ]
    print("\n".join(lines))


# =========================================================================== collect
def iter_chunks(start: date, end: date, chunk_days: int):
    cur = start
    while cur <= end:
        to = min(cur + timedelta(days=chunk_days - 1), end)
        yield cur, to
        cur = to + timedelta(days=1)


def _covered_dates(state: dict) -> set[date]:
    covered: set[date] = set()
    for cs in state.get("chunks", {}).values():
        if cs.get("complete") and cs.get("total_count", 0) > 0:
            d, e = date.fromisoformat(cs["from"]), date.fromisoformat(cs["to"])
            while d <= e:
                covered.add(d)
                d += timedelta(days=1)
    return covered


def collect_chunk(client: DataGoKrClient, paths: BikePaths, c_from: date, c_to: date, page_size: int) -> dict:
    """한 날짜 구간을 페이지 단위로 수집. 페이지마다 JSON 체크포인트 → 중단 후 이어받기 가능."""
    key = f"{ymd(c_from)}_{ymd(c_to)}"
    chunk_dir = paths.pages_dir / key
    chunk_dir.mkdir(parents=True, exist_ok=True)
    ps, page_no, total, n_rows, n_new = page_size, 1, None, 0, 0
    day_sum: dict[str, float] = {}
    while True:
        f = chunk_dir / f"p{page_no:05d}.json"
        rec = load_json(f)
        if rec is None:
            page = client.get(
                OP_RENTAL_RETURN,
                {
                    "lcgvmnInstCd": SEOUL_LCGVMN_CD,
                    "fromCrtrYmd": ymd(c_from),
                    "toCrtrYmd": ymd(c_to),
                    "pageNo": page_no,
                    "numOfRows": ps,
                    "type": RESPONSE_TYPE,
                },
            )
            if page_no == 1 and page.total_count and 0 < len(page.items) < min(page.total_count, ps):
                log.warning(f"{key}: 서버 페이지 제한 감지 numOfRows {ps} → {len(page.items)}")
                ps = len(page.items)
            rec = {
                "chunk": key,
                "page_no": page_no,
                "page_size": ps,
                "total_count": page.total_count,
                "n_items": len(page.items),
                "fetched_at": now_iso(),
                "items": page.items,
            }
            save_json(rec, f)
            n_new += 1
        ps = int(rec.get("page_size", ps))  # 재개 시 1페이지에 기록된 크기를 그대로 사용
        if total is not None and rec["total_count"] != total:
            log.warning(f"{key}: totalCount 변동 {total} → {rec['total_count']} (수집 중 원천 갱신 가능성)")
        total = int(rec["total_count"])
        n_rows += int(rec["n_items"])
        for it in rec["items"]:
            k = str(it.get("crtrYmd", ""))[:8]
            day_sum[k] = day_sum.get(k, 0.0) + _num(it.get("rntNocs"))
        n_pages = math.ceil(total / ps) if total else 0
        if rec["n_items"] == 0 or page_no >= n_pages:
            break
        page_no += 1
    if total and n_rows != total:
        log.warning(f"{key}: 수집 행 {n_rows} ≠ totalCount {total} (merge 단계에서 중복·누락 점검)")
    all_days = [c_from + timedelta(days=k) for k in range((c_to - c_from).days + 1)]
    zero_days = [d.isoformat() for d in all_days if day_sum.get(ymd(d), 0.0) <= 0]
    return {
        "from": c_from.isoformat(),
        "to": c_to.isoformat(),
        "complete": True,
        "total_count": total or 0,
        "n_rows": n_rows,
        "n_pages": page_no,
        "page_size": ps,
        "new_calls": n_new,
        "zero_days": zero_days,  # 서울 합계 0 → 미집계·미제공 (merge 에서 제외)
        "completed_at": now_iso(),
    }


def _num(x: Any) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return 0.0
    return 0.0 if math.isnan(v) else v


def collect(
    client: DataGoKrClient,
    paths: BikePaths,
    start: date,
    end: date,
    chunk_days: int,
    page_size: int,
    retry_zero_days: bool,
) -> None:
    state = load_json(paths.state_json, {"chunks": {}})
    covered = _covered_dates(state)
    chunks = list(iter_chunks(start, end, chunk_days))
    log.info(
        f"수집 {start} ~ {end}: {len(chunks)}개 구간({chunk_days}일 단위), "
        f"오늘 사용 {client.budget.used_today if client.budget else '?'}"
        f"/{client.budget.daily_limit if client.budget else '?'}회"
    )
    for i, (c_from, c_to) in enumerate(chunks, 1):
        key = f"{ymd(c_from)}_{ymd(c_to)}"
        cs = state["chunks"].get(key, {})
        if cs.get("complete"):
            if not (retry_zero_days and cs.get("zero_days")):
                continue
            shutil.rmtree(paths.pages_dir / key, ignore_errors=True)  # 캐시 페이지 삭제 후 재조회
            log.info(f"{key}: 합계 0 일자 {cs['zero_days']} 재수집")
        elif not cs and all((c_from + timedelta(days=k)) in covered for k in range((c_to - c_from).days + 1)):
            log.info(f"{key}: 다른 구간 크기로 이미 수집된 날짜 → 건너뜀")
            continue
        result = collect_chunk(client, paths, c_from, c_to, page_size)
        state["chunks"][key] = result
        save_json(state, paths.state_json)
        zd = result["zero_days"]
        flag = f" | 합계 0 일자 {len(zd)}일 {zd[:3]}{'...' if len(zd) > 3 else ''}" if zd else ""
        log.info(
            f"[{i}/{len(chunks)}] {key}: {result['n_rows']:,}행 / {result['n_pages']}페이지{flag}"
            f"  | 오늘 남은 호출 {client.budget.remaining if client.budget else '?'}"
        )
    log.info("요청 구간 수집 완료. 다음 단계: python -m data_provider.fetch_bike_data merge")


# =========================================================================== merge / status
def merge_pages(paths: BikePaths, table_dir: Path = TABLE_DIR) -> pd.DataFrame:
    files = sorted(paths.pages_dir.glob("*/p*.json"))
    if not files:
        raise SystemExit(f"체크포인트 페이지가 없습니다: {paths.pages_dir}")
    rows: list[dict[str, Any]] = []
    for f in files:
        rows.extend(load_json(f)["items"])
    df = rentals_to_frame(rows)
    n_raw = len(df)
    dup = df.duplicated(["station_id", "date"], keep=False)
    conflicts = 0
    if dup.any():
        nun = df[dup].groupby(["station_id", "date"])[["rental_count", "return_count"]].nunique()
        conflicts = int(nun.gt(1).any(axis=1).sum())
    df = df.drop_duplicates(["station_id", "date"], keep="last").sort_values(["date", "station_id"])
    bad_date = int(df["date"].isna().sum())
    df = df.dropna(subset=["date"])

    # 일자별 서울 합계: 0 이면 미집계·미제공 → 제외(전처리에서 '수집 공백일'로 처리)
    day = df.groupby("date").agg(
        total_rentals=("rental_count", "sum"),
        n_rows=("station_id", "size"),
        n_stations_nonzero=("rental_count", lambda s: int((s > 0).sum())),
    )
    ref = day["total_rentals"].where(day["total_rentals"] > 0).rolling(28, min_periods=7).median().shift(1)
    day["ratio_to_prev28_median"] = (day["total_rentals"] / ref).round(3)
    day["status"] = np.select(
        [day["total_rentals"] <= 0, day["ratio_to_prev28_median"] < 0.2],
        ["no_data_dropped", "low_check_manually"],
        "ok",
    )
    table_dir.mkdir(parents=True, exist_ok=True)
    day.reset_index().to_csv(table_dir / "bike_day_totals.csv", index=False, encoding="utf-8-sig")
    zero_days = day.index[day["status"] == "no_data_dropped"]
    low_days = [f"{d:%Y-%m-%d}" for d in day.index[day["status"] == "low_check_manually"]]
    df = df[~df["date"].isin(zero_days)]
    if df.empty:
        raise SystemExit("모든 일자의 서울 합계가 0입니다. scan 으로 데이터가 있는 구간을 먼저 확인하세요.")
    df.to_csv(paths.rental_csv, index=False, encoding="utf-8-sig")

    all_days = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
    present = set(df["date"].unique())
    missing_days = [d.date().isoformat() for d in all_days if d not in present]
    per_day = df.groupby("date")["station_id"].nunique()
    summary = {
        "rows_raw": n_raw,
        "rows_after_dedup": len(df),
        "duplicate_rows_removed": n_raw - len(df) - bad_date,
        "conflicting_duplicates": conflicts,
        "unparseable_date_rows": bad_date,
        "zero_total_days_dropped": [f"{d:%Y-%m-%d}" for d in zero_days],
        "low_total_days_check_manually": low_days,
        "date_range": [str(df["date"].min().date()), str(df["date"].max().date())],
        "n_days": int(df["date"].nunique()),
        "missing_days_in_range": missing_days,
        "n_stations": int(df["station_id"].nunique()),
        "stations_per_day": per_day.describe().round(1).to_dict(),
        "saved_to": rel_path(paths.rental_csv),
    }
    save_json(summary, table_dir / "bike_merge_summary.json")
    log.info(
        f"병합 완료: {len(df):,}행, {summary['n_stations']}개 대여소, {summary['date_range']}, "
        f"누락 일자 {len(missing_days)}일(합계 0 제외 {len(zero_days)}일 포함), 충돌 중복 {conflicts}건 → {paths.rental_csv}"
    )
    if missing_days:
        log.warning(f"누락 일자(처음 20개): {missing_days[:20]}")
    if low_days:
        log.warning(f"합계가 직전 28일 중앙값의 20% 미만인 날(폭설·폭우 또는 부분 집계 의심): {low_days[:20]}")
    return df


def status(paths: BikePaths, daily_limit: int) -> None:
    state = load_json(paths.state_json, {"chunks": {}})
    chunks = state.get("chunks", {})
    budget = CallBudget(paths.budget_json, daily_limit)
    done = [c for c in chunks.values() if c.get("complete")]
    zero_days = sorted(d for c in done for d in c.get("zero_days", []))
    partial = [d.name for d in paths.pages_dir.glob("*") if d.is_dir() and d.name not in chunks]
    print(f"완료 구간 {len(done)}개, 총 {sum(c.get('n_rows', 0) for c in done):,}행")
    if done:
        print(f"  기간: {min(c['from'] for c in done)} ~ {max(c['to'] for c in done)}")
    print(f"  서울 합계 0 일자 {len(zero_days)}일: {zero_days[:10]}{' ...' if len(zero_days) > 10 else ''}")
    print(f"  진행 중(미완료) 구간: {partial}")
    print(f"오늘({budget.today()}) 호출 {budget.used_today}/{daily_limit}, 남은 {budget.remaining}")


# =========================================================================== CLI
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="서울 따릉이 일별 대여/반납 수집 (data.go.kr 15126639)")
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR / BIKE_SUBDIR, help="원천 저장 폴더")
    p.add_argument("--page-size", type=int, default=DEFAULT_PAGE_SIZE, help="numOfRows (최대 1000)")
    p.add_argument("--daily-limit", type=int, default=DEFAULT_DAILY_CALL_LIMIT, help="KST 하루 최대 호출 수")
    sub = p.add_subparsers(dest="cmd", required=True)

    v = sub.add_parser("validate", help="응답 구조·집계 단위·제공 기간·결측 점검")
    v.add_argument("--probe-days", type=int, default=3, help="시험 조회 일수 (기본 3)")
    v.add_argument("--probe-end", help="시험 조회 종료일 YYYY-MM-DD (기본: 오늘-2일)")
    v.add_argument("--skip-coverage", action="store_true", help="제공 기간 탐색(약 60회 호출) 생략")

    s = sub.add_parser("scan", help="날짜별 실제 데이터 유무 지도 (표본 1일 = 호출 1회)")
    s.add_argument("--start", default=AVAILABILITY_SCAN_START, help=f"기본 {AVAILABILITY_SCAN_START}")
    s.add_argument("--end", help="기본: 오늘-1일")
    s.add_argument("--step-days", type=int, default=7, help="표본 간격 (기본 7일)")
    s.add_argument("--no-refine", action="store_true", help="경계 날짜 이분 탐색 생략")

    sub.add_parser("stations", help="서울 대여소 메타데이터 저장")

    c = sub.add_parser("collect", help="기간 수집 (체크포인트·재개 지원)")
    c.add_argument("--start", required=True, help="시작일 YYYY-MM-DD")
    c.add_argument("--end", help=f"종료일 YYYY-MM-DD (기본: 오늘-{LAG_GUARD_DAYS}일, 집계 지연 회피)")
    c.add_argument("--chunk-days", type=int, default=7, help="한 번에 조회할 일수 (기본 7, 재실행 시 동일 값 권장)")
    c.add_argument("--retry-zero-days", action="store_true", help="서울 합계 0 일자가 있던 구간을 다시 조회")

    sub.add_parser("merge", help="체크포인트 페이지 병합 → seoul_rental_daily.csv")
    sub.add_parser("status", help="수집 진행 현황 (API 호출 없음)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = BikePaths(args.raw_dir)
    paths.root.mkdir(parents=True, exist_ok=True)

    if args.cmd == "merge":
        merge_pages(paths)
        return 0
    if args.cmd == "status":
        status(paths, args.daily_limit)
        return 0

    if args.page_size > MAX_PAGE_SIZE:
        log.warning(f"--page-size {args.page_size} → {MAX_PAGE_SIZE} (서버 최대값, 초과 시 K10 오류)")
        args.page_size = MAX_PAGE_SIZE
    budget = CallBudget(paths.budget_json, args.daily_limit)
    client = DataGoKrClient(BIKE_API_BASE, load_service_key(), budget=budget, logger=log)
    try:
        if args.cmd == "validate":
            validate(client, paths, args)
        elif args.cmd == "scan":
            end = parse_date(args.end) if args.end else today_kst() - timedelta(days=1)
            info = scan_availability(
                client, parse_date(args.start), end, args.step_days, not args.no_refine, TABLE_DIR / "api_availability.csv"
            )
            save_json(info, TABLE_DIR / "api_availability_blocks.json")
            print_blocks(info)
        elif args.cmd == "stations":
            fetch_stations(client, paths, args.page_size)
        elif args.cmd == "collect":
            start = parse_date(args.start)
            end = parse_date(args.end) if args.end else today_kst() - timedelta(days=LAG_GUARD_DAYS)
            if start > end:
                raise SystemExit(f"시작일 {start} 이 종료일 {end} 보다 늦습니다.")
            collect(client, paths, start, end, args.chunk_days, args.page_size, args.retry_zero_days)
    except QuotaExceededError as e:
        log.error(f"호출 한도 도달: {e}\n  → 진행 상황은 체크포인트에 저장됨. 내일 같은 명령을 다시 실행하면 이어서 수집합니다.")
        return 2
    except AuthError as e:
        log.error(
            f"인증/승인 오류: {e}\n"
            "  → ① data.go.kr 에서 15126639 활용신청 '승인' 상태인지 ② 승인 직후라면 1~2시간 후 재시도"
            "  ③ .env 에 Decoding 키를 넣었는지 확인하세요."
        )
        return 3
    finally:
        log.info(f"이번 실행 API 호출 수: {client.n_calls} (오늘 누적 {budget.used_today}/{budget.daily_limit})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
