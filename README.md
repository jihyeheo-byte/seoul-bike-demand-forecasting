# 🚲 서울시 공공자전거 익일 수요예측

서울시 공공자전거 익일 수요를 예측하는 머신러닝 프로젝트

서울 강남구, 영등포구, 마포구, 광진구의 대여소별 다음 날 대여 건수를 예측합니다. 지난주 같은 요일과 최근 평균을 기준으로 삼아 모델별 오차를 비교하고, 날씨와 대기질 변수가 예측에 미치는 영향을 분석합니다.

## 실행 순서

1. Python 3.11 이상에서 `python -m pip install -r requirements.txt`를 실행합니다.
2. `.env.example`을 `.env`로 복사하고 공공데이터포털 인증키를 `DATA_GO_KR_API_KEY`에 설정합니다.
3. Bash에서 `bash runfile/collect_data.sh`로 대여 기록, 공휴일, 기상 자료를 수집합니다.
4. 에어코리아의 월별 최종확정 측정자료를 `data/raw/airquality/`에 XLSX 형식으로 넣습니다.
5. `python run.py all`로 전처리와 모델 실험을 실행합니다.

테스트는 `python -m pytest -q`로 실행합니다. 데이터, 인증키, 실험 결과 파일은 포함하지 않았습니다.
