#!/usr/bin/env bash
# 실험 전체 (저장소 루트에서 실행). 결과는 results/tables, results/figures 에 저장된다.
set -e

# 0) 전처리: data/raw → data/processed (원천 자료가 있을 때만. 없으면 저장소의 data/processed 를 그대로 사용)
# python -m data_provider.preprocess

python -m exp.exp_main e1                 # E1 모델 비교 (Set C: Baseline, Ridge, Random Forest, HGB)
python -m exp.exp_main ablation           # E2~E4 입력 변수 비교 (Set A / B / C), 날짜 부트스트랩 95% CI
python -m exp.exp_main e5                 # E5 지역별 성능 + 지역 간 전이
python -m exp.exp_error_analysis          # 조건별 오류 분석 (Random Forest, Set A)
python -m exp.exp_supplementary           # 단순 규칙 비교, 날씨 효과 분해, 자료 공개 시점, 강건성
python -m utils.figures                   # 결과 그림

python -m pytest -q                       # 누수 방지·수집 로직 테스트 (합성 데이터)
