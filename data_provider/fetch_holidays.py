"""공휴일(특일) 수집 — 한국천문연구원 특일 정보 OpenAPI (data.go.kr 15012690, getRestDeInfo).

대체공휴일·임시공휴일·선거일 등 '쉬는 날'을 포함한다.
15012690 활용신청이 아직 승인되지 않았다면 --source pkg 로 python `holidays` 패키지를 대체 사용할 수 있다
(임시공휴일 반영이 늦을 수 있음).

사용법
  python -m data_provider.fetch_holidays --years 2024 2025 2026
  python -m data_provider.fetch_holidays --years 2024 2025 2026 --source pkg
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from utils.config import (
    HOLIDAY_API_BASE,
    HOLIDAY_FILE,
    HOLIDAY_SUBDIR,
    OP_REST_DAY,
    RAW_DIR,
)
from data_provider.datagokr import ApiError, AuthError, DataGoKrClient, QuotaExceededError, load_service_key
from utils.tools import get_logger

log = get_logger("fetch_holidays", "fetch_holidays.log")


def fetch_from_api(years: list[int]) -> pd.DataFrame:
    client = DataGoKrClient(HOLIDAY_API_BASE, load_service_key(), logger=log)
    rows = []
    for y in years:
        for m in range(1, 13):
            page = client.get(
                OP_REST_DAY, {"solYear": y, "solMonth": f"{m:02d}", "numOfRows": 50, "pageNo": 1, "_type": "json"}
            )
            rows.extend(page.items)
        log.info(f"{y}년 특일 조회 완료 (누적 {len(rows)}건)")
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["date", "holiday_name", "is_holiday", "source"])
    return pd.DataFrame(
        {
            "date": pd.to_datetime(df["locdate"].astype(str), format="%Y%m%d"),
            "holiday_name": df.get("dateName"),
            "is_holiday": (df.get("isHoliday", "Y").astype(str).str.upper() == "Y").astype(int),
            "source": "KASI_15012690",
        }
    )


def fetch_from_package(years: list[int]) -> pd.DataFrame:
    try:
        import holidays
    except ImportError as e:
        raise SystemExit("pip install holidays 후 다시 실행하세요.") from e
    kr = holidays.KR(years=years)
    return pd.DataFrame(
        {
            "date": pd.to_datetime(list(kr.keys())),
            "holiday_name": list(kr.values()),
            "is_holiday": 1,
            "source": f"python-holidays {holidays.__version__}",
        }
    )


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="공휴일 수집 (특일 정보 API 15012690)")
    p.add_argument("--years", type=int, nargs="+", required=True)
    p.add_argument("--source", choices=["api", "pkg"], default="api")
    p.add_argument("--out", type=Path, default=RAW_DIR / HOLIDAY_SUBDIR / HOLIDAY_FILE)
    args = p.parse_args(argv)

    try:
        df = fetch_from_api(args.years) if args.source == "api" else fetch_from_package(args.years)
    except (AuthError, QuotaExceededError, ApiError) as e:
        log.error(f"특일 API 오류: {e}\n  → 15012690 활용신청 승인 여부 확인, 또는 --source pkg 로 대체")
        return 3

    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():  # 다른 연도 수집분과 합치기
        old = pd.read_csv(out_path, parse_dates=["date"])
        old = old[~old["date"].dt.year.isin(args.years)]
        df = pd.concat([old, df], ignore_index=True)
    df = df.drop_duplicates(["date", "holiday_name"]).sort_values("date")
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    log.info(f"공휴일 {int(df['is_holiday'].sum())}일 저장 → {out_path}")
    print(df[df["date"].dt.year.isin(args.years)].to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
