"""프로젝트 전역 설정: 경로, API 상수, 대상 자치구, 피처·분할 규칙.

실험 조건을 바꿀 때는 이 파일만 수정한다.
"""
from __future__ import annotations

from datetime import timedelta, timezone
from pathlib import Path

# --------------------------------------------------------------------------- 경로
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUT_DIR = PROJECT_ROOT / "results"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR = OUTPUT_DIR / "tables"
LOG_DIR = PROJECT_ROOT / "logs"

# data/raw 하위 폴더 이름 (preprocess --raw-dir 로 루트를 바꿔도 하위 구조는 동일)
BIKE_SUBDIR = "bike"
WEATHER_SUBDIR = "weather"
AIR_SUBDIR = "airquality"
HOLIDAY_SUBDIR = "holidays"

STATIONS_FILE = "stations_seoul.csv"            # fetch_bike_data stations 결과
RENTAL_FILE = "seoul_rental_daily.csv"          # fetch_bike_data merge 결과
STATION_MASTER_FILE = "seoul_station_master.csv"  # (선택) 서울 열린데이터광장 대여소 정보(거치대 수)
HOLIDAY_FILE = "holidays.csv"                   # fetch_holidays 결과

KST = timezone(timedelta(hours=9))
RANDOM_STATE = 42

# --------------------------------------------------------------------------- API
ENV_KEY_NAME = "DATA_GO_KR_API_KEY"

# 행정안전부·한국지역정보개발원 '전국 공영자전거 실시간 정보' (data.go.kr 15126639)
BIKE_API_BASE = "https://apis.data.go.kr/B551982/pbdo_v2"
OP_STATION_INFO = "/inf_101_00010001_v2"   # 대여소 정보 (ID, 이름, 주소, 위경도)
OP_REALTIME = "/inf_101_00010002_v2"       # 대여가능 자전거 현황 (실시간 스냅샷, 타깃 아님)
OP_RENTAL_RETURN = "/inf_101_00010003_v2"  # 대여소별 일별 대여/반납 건수  ← 타깃 원천
SEOUL_LCGVMN_CD = "1100000000"             # 서울특별시 지자체 코드
BIKE_API_COVERAGE_START = "2024-02-01"     # 포털 명시 시간범위 '2024년 2월 ~ 현재'

# 한국천문연구원 특일 정보 (data.go.kr 15012690)
HOLIDAY_API_BASE = "https://apis.data.go.kr/B090041/openapi/service/SpcdeInfoService"
OP_REST_DAY = "/getRestDeInfo"

MAX_PAGE_SIZE = 1000          # numOfRows > 1000 → K10 INVALID_REQUEST_PARAMETER_ERROR (2026-11 확인)
DEFAULT_PAGE_SIZE = 1000
DEFAULT_DAILY_CALL_LIMIT = 900  # 개발계정 일일 트래픽보다 약간 낮게 (마이페이지에서 실제 한도 확인 후 조정)
# 15126639 응답 특성 (2026-11 validate 결과):
#  - 어떤 날짜를 조회해도 '현재' 대여소 목록 전체(약 3,249개)를 0 포함 격자로 반환 → totalCount 로 제공 여부 판별 불가
#  - 미집계·미제공 일자는 서울 전체 합계가 0 → '데이터 없음'으로 처리
#  - 최근 2~3일은 아직 0 (집계 지연), 과거에도 통째로 비어 있는 구간이 있음 → scan 으로 확인
LAG_GUARD_DAYS = 5            # collect 기본 종료일 = 오늘 - N일
AVAILABILITY_SCAN_START = "2023-01-01"

# --------------------------------------------------------------------------- 연구 범위
# 입지 유형 정의: E5(권역별 성능·전이 실험)에서 그룹 키로 사용
DISTRICT_TYPES: dict[str, str] = {
    "영등포구": "업무·교통",
    "강남구": "업무·교통",
    "마포구": "한강·대학가·주거",
    "광진구": "한강·대학가·주거",
}
TARGET_DISTRICTS: list[str] = list(DISTRICT_TYPES)

# 분석 기간
#  - 시작: 15126639 데이터가 이어지는 최근 구간의 첫날 (2024-05-27~11-22 약 6개월 공백 이후)
#  - 종료: 에어코리아 확정자료(2026년은 월보 잠정치)가 있는 마지막 날 → Set C ablation 을 전 구간에서 평가 가능
ANALYSIS_START = "2024-11-23"
ANALYSIS_END = "2026-06-30"

# --------------------------------------------------------------------------- 외생 변수
ASOS_STATION_ID = 108          # 기상청 종관기상관측 서울 지점
RAIN_THRESHOLD_MM = 0.1        # 기상청 '강수일' 기준 (일강수량 0.1mm 이상)
MIN_WEATHER_HOURS = 12         # 시간자료 → 일자료 집계 시 최소 관측 시간 수
AQ_NETWORK = "도시대기"          # 에어코리아 측정망 필터 (도로변대기 제외)

# --------------------------------------------------------------------------- 피처·분할
# 행의 date = 예측 대상일 t (= D+1). 모든 피처는 t-1(= D) 이전 정보만 사용.
LAGS: tuple[int, ...] = (1, 7, 14)
ROLLING_WINDOWS: tuple[int, ...] = (7, 28)
EXOG_LAG_DAYS = 1              # 기상·대기질은 t - EXOG_LAG_DAYS 일자 관측값을 피처로 사용
EXOG_FFILL_LIMIT = 2           # 외생 변수 결측은 과거 값으로만 최대 N일 전방 채움 (역방향 금지)
WARMUP_DAYS = max(max(LAGS), max(ROLLING_WINDOWS))  # 전체 기간 앞부분 제외 일수
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train / val / test (날짜 기준 시간순)

# 수집 응답에 대여소-일자 행이 없을 때: 그날 서울 전체 응답이 존재하면 0건으로 간주
# (15126639 는 0건 행도 반환하므로 실제로는 거의 발생하지 않음)
ZERO_FILL_ABSENT = True

# API 가 현재 대여소 목록으로 과거 날짜까지 0을 채워 주므로:
#  - 대여소 활성 시작일 = 첫 대여(>0) 발생일 (그 이전 0은 '설치 전'으로 보고 패널에서 제외)
#  - 연속 0건이 DORMANT_RUN_DAYS 이상인 구간은 '휴면(폐쇄·정비)'으로 보고 학습·평가에서 제외 (패널에는 남김)
DORMANT_RUN_DAYS = 14
