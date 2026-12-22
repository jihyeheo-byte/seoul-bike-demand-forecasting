"""모델 정의: 전처리(결측 보간·스케일링·인코딩)와 추정기를 하나의 sklearn Pipeline 으로 묶는다.

Pipeline 전체를 train(또는 train+val)에 fit 하므로 보간 중앙값·표준화 평균/분산·인코딩 범주는
항상 학습 구간에서만 계산된다 (평가 구간 정보 누수 방지).
"""
from __future__ import annotations

from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from utils.config import RANDOM_STATE

# 선형 모델에서는 요일·월을 수치가 아닌 범주로 취급 (월요일=0 … 일요일=6 의 선형 관계 가정 방지)
LINEAR_EXTRA_CATEGORICAL = ["weekday", "month"]

# 하이퍼파라미터 후보: val MAE 로 선택 (E1: 동일 피처셋·동일 평가 구간)
PARAM_GRIDS: dict[str, list[dict[str, Any]]] = {
    "ridge": [{"alpha": a} for a in (0.1, 1.0, 10.0, 100.0)],
    "rf": [
        {"n_estimators": 150, "min_samples_leaf": leaf, "max_features": 0.5, "max_samples": 0.5}
        for leaf in (10, 30)
    ],
    "hgb": [
        {"learning_rate": lr, "max_iter": it, "max_leaf_nodes": 63, "min_samples_leaf": 40, "l2_regularization": 1.0}
        for lr in (0.05, 0.1)
        for it in (300, 800)
    ],
}
MODEL_LABELS = {
    "baseline": "Baseline (lag_7)",
    "ridge": "Ridge",
    "rf": "Random Forest",
    "hgb": "HistGradientBoosting",
}


def _split(features: list[str], categorical: list[str]) -> tuple[list[str], list[str]]:
    cat = [f for f in features if f in categorical]
    return [f for f in features if f not in cat], cat


def make_ridge(features: list[str], categorical: list[str], alpha: float = 1.0) -> Pipeline:
    num, cat = _split(features, list(categorical) + LINEAR_EXTRA_CATEGORICAL)
    pre = ColumnTransformer(
        [
            ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), num),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ]
    )
    return Pipeline([("pre", pre), ("model", Ridge(alpha=alpha))])


def make_rf(features: list[str], categorical: list[str], **params: Any) -> Pipeline:
    num, cat = _split(features, categorical)
    pre = ColumnTransformer(
        [
            ("num", SimpleImputer(strategy="median"), num),
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cat),
        ]
    )
    model = RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1, **params)
    return Pipeline([("pre", pre), ("model", model)])


def make_hgb(features: list[str], categorical: list[str], **params: Any) -> Pipeline:
    """결측은 HGB 가 직접 처리. district(4개)는 범주형, station_id(수백 개 > 255)는 순서형 코드로 사용."""
    num, cat = _split(features, categorical)
    pre = ColumnTransformer(
        [
            ("num", "passthrough", num),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1),
                cat,
            ),
        ]
    )
    cat_mask = [False] * len(num) + [c == "district" for c in cat]
    model = HistGradientBoostingRegressor(
        random_state=RANDOM_STATE, early_stopping=False, categorical_features=cat_mask, **params
    )
    return Pipeline([("pre", pre), ("model", model)])


FACTORIES = {"ridge": make_ridge, "rf": make_rf, "hgb": make_hgb}


def build_model(name: str, features: list[str], categorical: list[str], params: dict[str, Any]) -> Pipeline:
    return FACTORIES[name](features, categorical, **params)
