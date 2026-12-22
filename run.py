"""실험 파이프라인 실행기 (저장소 루트에서 실행).

  python run.py experiments          # data/processed 학습 표로 실험 전체: E1 → E2~E4 → E5 → 오류 분석 → 보충 분석 → 그림
  python run.py all                  # 원천 자료(data/raw)로 전처리부터 전체 다시 실행
  python run.py e1 ablation          # 원하는 단계만 순서대로

단계: preprocess, e1, ablation, e5, error, supplementary, figures
원천 자료 수집은 runfile/collect_data.sh 참고.
"""
from __future__ import annotations

import argparse
import sys
import time


def _preprocess() -> int:
    from data_provider import preprocess
    return preprocess.main([])


def _e1() -> int:
    from exp import exp_main
    return exp_main.main(["e1"])            # E1 모델 비교 (Set C)


def _ablation() -> int:
    from exp import exp_main
    return exp_main.main(["ablation"])      # E2~E4 입력 변수 ablation (Set A / B / C)


def _e5() -> int:
    from exp import exp_main
    return exp_main.main(["e5"])            # E5 지역별 성능 + 지역 간 전이


def _error() -> int:
    from exp import exp_error_analysis
    return exp_error_analysis.main([])      # 조건별 오류 분석 (RF Set A)


def _supplementary() -> int:
    from exp import exp_supplementary
    return exp_supplementary.main()         # 단순 규칙 비교, 날씨 효과, 자료 공개 시점, 강건성


def _figures() -> int:
    from utils import figures
    return figures.main([])


STAGES = {
    "preprocess": _preprocess,
    "e1": _e1,
    "ablation": _ablation,
    "e5": _e5,
    "error": _error,
    "supplementary": _supplementary,
    "figures": _figures,
}
GROUPS = {
    "experiments": ["e1", "ablation", "e5", "error", "supplementary", "figures"],
    "all": ["preprocess", "e1", "ablation", "e5", "error", "supplementary", "figures"],
}


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):  # Windows 콘솔(cp949)·파일 리다이렉트에서도 한글·기호 로그가 깨지지 않게
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    p = argparse.ArgumentParser(description="서울 따릉이 대여소별 다음날 대여 수 예측 실험")
    p.add_argument("stages", nargs="+", choices=[*GROUPS, *STAGES], help="실행할 단계 또는 묶음")
    a = p.parse_args(argv)
    order = [s for name in a.stages for s in GROUPS.get(name, [name])]
    for stage in order:
        t0 = time.time()
        print(f"\n===== {stage}", flush=True)
        rc = STAGES[stage]() or 0
        print(f"===== {stage} 완료 ({time.time() - t0:.0f}초)", flush=True)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
