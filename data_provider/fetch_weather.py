"""기상청 ASOS 시간자료 수집 — data.go.kr 15057210 (AsosHourlyInfoService/getWthrDataList).

기상자료개방포털 CSV 수동 다운로드 대신 같은 데이터를 API 로 받는다.
결과는 포털 CSV 와 같은 한글 헤더(지점, 일시, 기온(°C), 강수량(mm), 풍속(m/s), 습도(%), 시정(10m))로
data/raw/weather/ 에 저장하므로 preprocess.load_weather 가 그대로 읽는다.

  * 종료일은 전일(D-1)까지만 제공
  * 강수량(rn) 공란 = 무강수 (전처리에서 0 처리)
  * 월 단위로 조회 (한 달 ≤ 744행 → numOfRows 999 로 보통 1회 호출)

사용법
  python -m data_provider.fetch_weather --start 2024-10-01 --end 2026-11-28
"""
from __future__ import annotations

import argparse
import sys
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd

from utils.config import ASOS_STATION_ID, KST, RAW_DIR, WEATHER_SUBDIR
from data_provider.datagokr import ApiError, AuthError, DataGoKrClient, QuotaExceededError, load_service_key
from utils.tools import get_logger

log = get_logger("fetch_weather", "fetch_weather.log")

ASOS_HOURLY_BASE = "https://apis.data.go.kr/1360000/AsosHourlyInfoService"
OP_HOURLY = "/getWthrDataList"
PAGE = 999

# API 필드 → 기상자료개방포털 CSV 헤더
FIELD_MAP = {
    "stnId": "지점",
    "stnNm": "지점명",
    "tm": "일시",
    "ta": "기온(°C)",
    "rn": "강수량(mm)",
    "ws": "풍속(m/s)",
    "wd": "풍향(16방위)",
    "hm": "습도(%)",
    "vs": "시정(10m)",
    "dsnw": "적설(cm)",
}


def month_ranges(start: date, end: date):
    cur = start
    while cur <= end:
        nxt = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
        yield cur, min(nxt - timedelta(days=1), end)
        cur = nxt


def fetch_month(client: DataGoKrClient, a: date, b: date, stn: int) -> list[dict]:
    rows: list[dict] = []
    page_no = 1
    while True:
        page = client.get(
            OP_HOURLY,
            {
                "pageNo": page_no,
                "numOfRows": PAGE,
                "dataType": "JSON",
                "dataCd": "ASOS",
                "dateCd": "HR",
                "startDt": a.strftime("%Y%m%d"),
                "startHh": "00",
                "endDt": b.strftime("%Y%m%d"),
                "endHh": "23",
                "stnIds": stn,
            },
        )
        rows.extend(page.items)
        if not page.items or len(rows) >= page.total_count:
            return rows
        page_no += 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="기상청 ASOS 시간자료 수집 (data.go.kr 15057210)")
    p.add_argument("--start", required=True, help="YYYY-MM-DD")
    p.add_argument("--end", help="YYYY-MM-DD (기본·최대: 어제)")
    p.add_argument("--stn", type=int, default=ASOS_STATION_ID)
    p.add_argument("--out-dir", type=Path, default=RAW_DIR / WEATHER_SUBDIR)
    a = p.parse_args(argv)

    yesterday = datetime.now(KST).date() - timedelta(days=1)
    start = date.fromisoformat(a.start)
    end = min(date.fromisoformat(a.end), yesterday) if a.end else yesterday
    client = DataGoKrClient(ASOS_HOURLY_BASE, load_service_key(), logger=log)
    rows: list[dict] = []
    try:
        for m0, m1 in month_ranges(start, end):
            got = fetch_month(client, m0, m1, a.stn)
            rows.extend(got)
            log.info(f"{m0:%Y-%m}: {len(got)}행")
    except AuthError as e:
        log.error(f"인증/승인 오류: {e}\n  → data.go.kr 에서 15057210(기상청 ASOS 시간자료) 활용신청 후 다시 실행")
        return 3
    except (QuotaExceededError, ApiError) as e:
        log.error(f"API 오류: {e} (지금까지 {len(rows)}행)")
        if not rows:
            return 2

    df = pd.DataFrame(rows)
    keep = [c for c in FIELD_MAP if c in df.columns]
    df = df[keep].rename(columns=FIELD_MAP)
    ts = pd.to_datetime(df["일시"].astype(str).str.strip(), errors="coerce", format="mixed")
    df["일시"] = ts.dt.strftime("%Y-%m-%d %H:%M")  # 포털 CSV 형식 (':' 포함 → 시간자료로 인식)
    df = df.dropna(subset=["일시"]).drop_duplicates("일시").sort_values("일시")

    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = a.out_dir / f"asos{a.stn}_hourly_{start:%Y%m%d}_{end:%Y%m%d}.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")
    expected = ((end - start).days + 1) * 24
    log.info(f"{len(df):,}행 저장 (기대 {expected:,}행, 누락 {expected - len(df):,}시간) → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
