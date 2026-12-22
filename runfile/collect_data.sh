#!/usr/bin/env bash
# 원천 자료 수집 (저장소 루트에서 실행). 결과는 data/raw/ 에 저장된다.
# 먼저 .env.example 을 .env 로 복사하고 공공데이터포털 인증키를 넣는다.
set -e

# 1) 따릉이 대여·반납 (data.go.kr 15126639)
python -m data_provider.fetch_bike_data validate                     # 응답 구조·집계 단위 점검
python -m data_provider.fetch_bike_data scan --start 2022-07-01 --step-days 7   # 날짜별 자료 유무
python -m data_provider.fetch_bike_data stations                     # 대여소 정보
python -m data_provider.fetch_bike_data collect --start 2024-11-23 --end 2026-06-30
#   하루 호출 한도에 걸리면 다음 날 같은 명령을 다시 실행하면 이어서 받는다
python -m data_provider.fetch_bike_data status
python -m data_provider.fetch_bike_data merge

# 2) 공휴일 (data.go.kr 15012690, 미승인 시 --source pkg)
python -m data_provider.fetch_holidays --years 2024 2025 2026

# 3) 기상 (기상청 ASOS 서울 108 시간자료, data.go.kr 15057210)
python -m data_provider.fetch_weather --start 2024-11-01 --end 2026-06-30

# 4) 대기질: 에어코리아 > 통계정보 > 최종확정 측정자료에서 월별 xlsx 를 받아
#    data/raw/airquality/ 에 넣는다 (API 없음, 수동 다운로드)
