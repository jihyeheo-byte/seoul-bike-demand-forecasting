"""공통 유틸: 로깅, 인코딩 자동 판별 CSV 읽기, JSON 저장, 상대 경로 표기."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from utils.config import LOG_DIR, PROJECT_ROOT


def get_logger(name: str, log_file: str | None = None) -> logging.Logger:
    """콘솔 + (선택) logs/<log_file> 로 기록하는 로거."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%Y-%m-%d %H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    if log_file:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(LOG_DIR / log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger


def read_csv_auto(path: Path, **kwargs: Any) -> pd.DataFrame:
    """기상청·에어코리아 CSV(cp949)와 UTF-8 CSV를 모두 읽는다."""
    last_err: Exception | None = None
    for enc in ("utf-8-sig", "cp949", "euc-kr", "utf-8"):
        try:
            return pd.read_csv(path, encoding=enc, **kwargs)
        except UnicodeDecodeError as e:
            last_err = e
    raise ValueError(f"인코딩을 판별할 수 없습니다: {path} ({last_err})")


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)  # 원자적 교체: 중간에 중단돼도 기존 체크포인트가 깨지지 않음


def load_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def rel_path(path: Path) -> str:
    """결과 파일에 남길 경로: 저장소 루트 기준 상대 경로 (로컬 절대 경로를 남기지 않음)."""
    path = Path(path).resolve()
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def normalize_col(name: str) -> str:
    """'평균 풍속(m/s)' → '평균풍속' 처럼 공백·단위를 제거한 비교용 이름."""
    import re

    name = str(name).replace("℃", "°C")
    name = re.sub(r"\(.*?\)", "", name)
    return re.sub(r"\s+", "", name)
