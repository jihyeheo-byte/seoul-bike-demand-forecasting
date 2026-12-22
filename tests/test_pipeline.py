"""합성 데이터로 수집(체크포인트·재개)과 전처리(누수 방지) 로직을 검증한다.

실행:  python -m pytest -q
실제 API·원천 파일 없이 돌아가므로 코드 수정 후 회귀 테스트로 사용한다.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_provider import fetch_bike_data as fb
from data_provider import preprocess as pp
from data_provider.datagokr import ApiPage, AuthError, QuotaExceededError, parse_response

STATIONS = {
    "ST-1": ("101. 여의도역", "서울특별시 영등포구 여의대로 1"),
    "ST-2": ("102. 영등포시장", "서울특별시 영등포구 영중로 2"),
    "ST-3": ("201. 강남역", "서울특별시 강남구 강남대로 3"),
    "ST-4": ("202. 삼성역", "서울특별시 강남구 테헤란로 4"),
    "ST-5": ("301. 망원한강공원", "서울특별시 마포구 마포나루길 5"),
    "ST-6": ("302. 홍대입구", "서울특별시 마포구 양화로 6"),
    "ST-7": ("401. 뚝섬유원지", "서울특별시 광진구 강변북로 7"),
    "ST-8": ("402. 건대입구", "서울특별시 광진구 능동로 8"),
    "ST-9": ("501. 광화문", "서울특별시 종로구 세종대로 9"),
}
START, END = pd.Timestamp("2024-03-01"), pd.Timestamp("2024-07-31")
OUTAGE = pd.Timestamp("2024-05-10")
LATE_STATION, LATE_START = "ST-8", pd.Timestamp("2024-04-15")
DORMANT_STATION = "ST-6"
DORMANT = (pd.Timestamp("2024-06-01"), pd.Timestamp("2024-06-20"))
SPIKE = ("ST-5", pd.Timestamp("2024-07-20"))  # test 구간 급증일 (축제 등)


# =========================================================================== fixtures
def _rentals() -> pd.DataFrame:
    """실제 API처럼 현재 대여소 격자 전체를 반환(설치 전·휴면은 0). 공백일은 merge 에서 제거된 상태."""
    rng = np.random.default_rng(0)
    rows = []
    for d in pd.date_range(START, END):
        if d == OUTAGE:
            continue
        for sid in STATIONS:
            lam = 30 + 15 * (d.dayofweek >= 5) + 5 * int(sid[-1])
            n = max(int(rng.poisson(lam)), 1)
            if (sid == LATE_STATION and d < LATE_START) or (
                sid == DORMANT_STATION and DORMANT[0] <= d <= DORMANT[1]
            ):
                n = 0
            elif (sid, d) == SPIKE:
                n = 400
            elif rng.random() < 0.03 and d != LATE_START:  # 응답에서 행이 빠진 상황
                continue
            rows.append({"rntstnId": sid, "rntstnNm": STATIONS[sid][0], "crtrYmd": d.strftime("%Y%m%d"),
                         "rntNocs": str(n), "rtnNocs": str(n - 1), "lcgvmnInstCd": "1100000000"})
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def raw_dir(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("raw")
    for sub in ("bike", "weather", "airquality", "holidays"):
        (root / sub).mkdir()

    st = fb.stations_to_frame(
        [{"rntstnId": k, "rntstnNm": v[0], "roadNmAddr": v[1], "lat": "37.5", "lot": "127.0"} for k, v in STATIONS.items()]
    )
    st.to_csv(root / "bike" / "stations_seoul.csv", index=False, encoding="utf-8-sig")
    fb.rentals_to_frame(_rentals().to_dict("records")).to_csv(
        root / "bike" / "seoul_rental_daily.csv", index=False, encoding="utf-8-sig"
    )

    rng = np.random.default_rng(1)
    hours = pd.date_range("2024-02-20", "2024-07-31 23:00", freq="h")
    temp = 10 + 10 * np.sin(np.arange(len(hours)) / 24 / 365 * 2 * np.pi) + rng.normal(0, 2, len(hours))
    precip = np.where(rng.random(len(hours)) < 0.05, rng.gamma(1.5, 2, len(hours)).round(1), np.nan)
    w = pd.DataFrame({"지점": 108, "지점명": "서울", "일시": hours.strftime("%Y-%m-%d %H:%M"),
                      "기온(°C)": temp.round(1), "기온 QC플래그": "", "강수량(mm)": precip,
                      "풍속(m/s)": rng.uniform(0, 6, len(hours)).round(1), "습도(%)": rng.integers(30, 95, len(hours)),
                      "이슬점온도(°C)": 0.0, "시정(10m)": rng.integers(500, 2000, len(hours))})
    w.to_csv(root / "weather" / "OBS_ASOS_TIM_2024.csv", index=False, encoding="cp949")

    aq_rows = []
    for d in pd.date_range("2024-02-20", "2024-07-31"):
        for gu in ("영등포구", "강남구", "마포구", "종로구"):  # 광진구 없음 → 서울 평균 대체 검증
            for hh in (1, 8, 16, 24):
                aq_rows.append({"지역": f"서울 {gu}", "망": "도시대기", "측정소코드": "111", "측정소명": gu,
                                "측정일시": f"{d:%Y%m%d}{hh:02d}", "SO2": 0.003, "CO": 0.4,
                                "O3": round(float(rng.uniform(0.01, 0.05)), 3), "NO2": 0.02,
                                "PM10": -999 if rng.random() < 0.02 else int(rng.integers(10, 80)),
                                "PM25": int(rng.integers(5, 40)), "주소": f"서울 {gu} 어딘가"})
        aq_rows.append({"지역": "경기 수원시", "망": "도시대기", "측정소코드": "999", "측정소명": "수원",
                        "측정일시": f"{d:%Y%m%d}01", "SO2": 0, "CO": 0, "O3": 0.9, "NO2": 0, "PM10": 999,
                        "PM25": 999, "주소": "경기"})
    pd.DataFrame(aq_rows).to_csv(root / "airquality" / "2024_confirmed.csv", index=False, encoding="cp949")

    pd.DataFrame({"date": ["2024-03-01", "2024-04-10", "2024-05-06", "2024-05-15", "2024-06-06"],
                  "holiday_name": ["삼일절", "국회의원선거", "대체공휴일", "부처님오신날", "현충일"],
                  "is_holiday": 1, "source": "test"}).to_csv(root / "holidays" / "holidays.csv", index=False)
    return root


@pytest.fixture(scope="module")
def processed_out(raw_dir, tmp_path_factory) -> tuple[Path, dict]:
    out = tmp_path_factory.mktemp("processed")
    summary = pp.run(raw_dir, out, out / "tables", pp.TARGET_DISTRICTS, None, None, True, False)
    return out, summary


@pytest.fixture(scope="module")
def processed(processed_out):
    out, summary = processed_out
    panel = pd.read_parquet(out / "panel_full.parquet")
    model = pd.read_parquet(out / "model_table.parquet")
    fs = pd.read_json(out / "feature_sets.json", typ="series")
    return summary, panel, model, fs


# =========================================================================== preprocess
def test_district_filter_and_late_station(processed):
    _, panel, _, _ = processed
    assert set(panel["district"]) == set(pp.TARGET_DISTRICTS)  # 종로구 제외
    late = panel[panel["station_id"] == LATE_STATION]
    assert late["date"].min() == LATE_START  # 첫 대여 이전 0(설치 전)은 패널에서 제거


def test_dormant_run_excluded(processed):
    summary, panel, model, _ = processed
    s = panel[panel["station_id"] == DORMANT_STATION].set_index("date")
    window = s.loc[DORMANT[0]:DORMANT[1]]
    assert window["is_dormant"].eq(1).all() and window["split"].eq("excluded").all()
    assert s.loc[DORMANT[1] + pd.Timedelta(days=1), "is_dormant"] == 0
    assert not ((model["station_id"] == DORMANT_STATION) & model["date"].between(*DORMANT)).any()
    assert summary["panel"]["preinstall_zero_rows_dropped"] > 0


def test_lags_use_only_past(processed):
    _, panel, _, _ = processed
    s = panel[panel["station_id"] == "ST-3"].set_index("date")
    t = pd.Timestamp("2024-06-20")
    assert s.loc[t, "lag_1"] == s.loc[t - pd.Timedelta(days=1), "rental_count"]
    assert s.loc[t, "lag_7"] == s.loc[t - pd.Timedelta(days=7), "rental_count"]
    window = s.loc[t - pd.Timedelta(days=7): t - pd.Timedelta(days=1), "rental_count"]
    assert np.isclose(s.loc[t, "rolling_mean_7"], window.mean())
    # 대상일 값을 크게 바꿔도 해당 행의 피처는 변하지 않아야 함
    p2 = panel.copy()
    p2.loc[(p2["station_id"] == "ST-3") & (p2["date"] == t), "rental_count"] = 10_000
    p2 = pp.add_lag_features(p2.drop(columns=[f"lag_{k}" for k in pp.LAGS] + [f"rolling_mean_{w}" for w in pp.ROLLING_WINDOWS]))
    row = p2[(p2["station_id"] == "ST-3") & (p2["date"] == t)].iloc[0]
    for c in [f"lag_{k}" for k in pp.LAGS] + [f"rolling_mean_{w}" for w in pp.ROLLING_WINDOWS]:
        assert row[c] == pytest.approx(s.loc[t, c], nan_ok=True)


def test_outage_and_zero_fill(processed):
    summary, panel, model, _ = processed
    out = panel[panel["date"] == OUTAGE]
    assert out["rental_count"].isna().all() and (out["split"] == "excluded").all()
    nxt = panel[panel["date"] == OUTAGE + pd.Timedelta(days=1)]
    assert nxt["lag_1"].isna().all()
    assert summary["panel"]["zero_filled_share_pct"] > 0
    assert OUTAGE not in set(model["date"])


def test_weather_is_previous_day(processed, raw_dir):
    _, panel, _, _ = processed
    w = pp.load_weather(pp.RawPaths(raw_dir)).set_index("date")
    t = pd.Timestamp("2024-06-20")
    row = panel[panel["date"] == t].iloc[0]
    assert row["temperature_lag1"] == pytest.approx(w.loc[t - pd.Timedelta(days=1), "temperature"])
    assert row["eval_temperature"] == pytest.approx(w.loc[t, "temperature"])
    assert set(panel["is_rain_lag1"].dropna().unique()) <= {0.0, 1.0}


def test_weather_day_is_01_to_24h(raw_dir):
    """시간자료 HH:00 = 직전 1시간 관측 → 그날 = 01:00 ~ 다음날 00:00 (기상청 일자료 기준)."""
    raw = pd.read_csv(raw_dir / "weather" / "OBS_ASOS_TIM_2024.csv", encoding="cp949")
    day = (pd.to_datetime(raw["일시"]) - pd.Timedelta(hours=1)).dt.normalize()
    expect = raw.assign(day=day).groupby("day").agg(p=("강수량(mm)", lambda s: s.fillna(0).sum()),
                                                     tmax=("기온(°C)", "max"))
    w = pp.load_weather(pp.RawPaths(raw_dir)).set_index("date")
    days = pd.date_range("2024-02-21", "2024-07-30")
    assert np.allclose(w.loc[days, "precipitation"], expect.loc[days, "p"])
    assert np.allclose(w.loc[days, "temp_max"], expect.loc[days, "tmax"])
    # 00:00 값이 당일로 들어가는 옛 방식이면 강수 합이 달라지는 날이 생겨야 한다 (테스트가 실제로 구분하는지 확인)
    old = raw.groupby(pd.to_datetime(raw["일시"]).dt.normalize())["강수량(mm)"].apply(lambda s: s.fillna(0).sum())
    assert not np.allclose(w.loc[days, "precipitation"], old.loc[days])


def test_airquality_district_and_fallback(processed):
    summary, panel, _, _ = processed
    assert summary["airquality"]["seoul_mean_fallback_pct"]["pm10_lag1"] > 0  # 광진구 → 서울 평균
    gj = panel[(panel["district"] == "광진구") & (panel["date"] > START + pd.Timedelta(days=3))]
    assert gj["pm10_lag1"].notna().all()
    assert panel["pm10_lag1"].max() < 999  # 수원 등 서울 외 측정소 제외, -999 결측 처리


def test_split_and_feature_sets(processed):
    _, _, model, fs = processed
    mx = model.groupby("split")["date"].agg(["min", "max"])
    assert mx.loc["train", "max"] < mx.loc["val", "min"] and mx.loc["val", "max"] < mx.loc["test", "min"]
    a, b, c = set(fs["set_A"]), set(fs["set_B"]), set(fs["set_C"])
    assert a < b < c
    assert not any(x.startswith("eval_") or x == "rental_count" for x in c)
    assert model["baseline_pred"].notna().all()
    assert model.loc[model["date"] == "2024-06-06", "is_holiday"].eq(1).all()
    assert model.loc[model["date"] == "2024-06-07", "is_offday_lag1"].eq(1).all()  # 전날 공휴일


# =========================================================================== E1
def test_e1_runs_and_never_uses_test_for_selection(processed_out, monkeypatch):
    from exp import exp_main as ex

    out, _ = processed_out
    seen_val_sizes = []
    real = ex.metrics

    def spy(y, pred):  # 후보 선택 단계에서 평가되는 표본이 val 뿐인지 기록
        seen_val_sizes.append(len(y))
        return real(y, pred)

    monkeypatch.setattr(ex, "metrics", spy)
    tiny = {"ridge": [{"alpha": 1.0}, {"alpha": 10.0}], "rf": [{"n_estimators": 20, "min_samples_leaf": 5}],
            "hgb": [{"max_iter": 50}]}
    res = ex.run_e1(out, out / "tables", "set_C", ("ridge", "rf", "hgb"), grids=tiny)
    model = pd.read_parquet(out / "model_table.parquet")
    n_val, n_test = (model["split"] == "val").sum(), (model["split"] == "test").sum()
    # baseline(val,test) 2회 + 후보 4개(val) + 최종 3개(test)
    assert seen_val_sizes.count(n_val) == 1 + 4 and seen_val_sizes.count(n_test) == 1 + 3
    assert set(res["model"]) == {"baseline", "ridge", "rf", "hgb"}
    assert (res["mae"] >= 0).all()
    preds = pd.read_parquet(out / "predictions_e1_set_C.parquet")
    assert len(preds) == n_test and (preds[["pred_ridge", "pred_rf", "pred_hgb"]] >= 0).all().all()
    assert not preds.duplicated(["station_id", "date"]).any()


def test_day_block_bootstrap_detects_known_difference():
    from exp.exp_main import day_block_bootstrap

    rng = np.random.default_rng(0)
    dates = pd.Series(np.repeat(pd.date_range("2026-04-01", periods=60), 50))
    y = rng.poisson(40, len(dates)).astype(float)
    a = y + rng.normal(0, 10, len(y))
    better = y + rng.normal(0, 5, len(y))
    same = a + rng.normal(0, 0.01, len(y))
    r = day_block_bootstrap(dates, y, a, better, n_boot=500)
    assert r["delta_mae"] < 0 and r["delta_mae_ci_high"] < 0 and r["p_value"] < 0.01
    r0 = day_block_bootstrap(dates, y, a, same, n_boot=500)
    assert r0["delta_mae_ci_low"] <= 0 <= r0["delta_mae_ci_high"]


def test_ablation_outputs(processed_out):
    from exp import exp_main as ex

    out, _ = processed_out
    tiny = {"ridge": [{"alpha": 1.0}], "hgb": [{"max_iter": 30}]}
    r = ex.run_ablation(out, out / "tables", ("ridge", "hgb"), grids=tiny, n_boot=200)
    assert set(r["results"]["feature_set"]) == {"set_A", "set_B", "set_C"}
    sig = r["significance"]
    assert len(sig) == 2 * 3 and (sig["delta_mae_ci_low"] <= sig["delta_mae_ci_high"]).all()
    cond = r["by_condition"]
    assert {"전체", "평일", "주말·공휴일"} <= set(cond["condition"])
    preds = pd.read_parquet(out / "predictions_ablation.parquet")
    assert {"pred_ridge__set_A", "pred_hgb__set_C"} <= set(preds.columns)


def test_e5_pooled_and_transfer(processed_out):
    from exp import exp_main as ex

    out, _ = processed_out
    tiny = {"rf": {"n_estimators": 10, "min_samples_leaf": 5}, "ridge": {"alpha": 1.0}}
    r = ex.run_e5(out, out / "tables", "set_A", ("rf", "ridge"), params=tiny)
    pooled = r["pooled"]
    assert set(pp.TARGET_DISTRICTS) <= set(pooled["unit"]) and {"유형:업무·교통", "유형:한강·대학가·주거"} <= set(pooled["unit"])
    tr = r["transfer"]
    d = tr[tr["level"] == "district"]
    assert len(d) == 2 * 2 * 4 * 4  # 변형 2 × 모델 2 × 원천 4 × 대상 4
    assert np.allclose(tr.loc[tr["in_domain"], "transfer_penalty_pct"], 0)
    assert {"급증일", "주말·공휴일"} <= set(r["pooled_condition"]["condition"])
    preds = pd.read_parquet(out / "predictions_e5.parquet")
    assert preds["transfer_rf_영등포구_to_마포구"].notna().sum() == (preds["district"] == "마포구").sum()


def test_error_analysis_outputs(processed_out, raw_dir):
    from exp import exp_error_analysis as ea
    from exp import exp_main as ex

    out, _ = processed_out
    tiny = {"ridge": [{"alpha": 1.0}], "hgb": [{"max_iter": 30}]}
    ex.run_ablation(out, out / "tables", ("ridge", "hgb"), grids=tiny, n_boot=50)
    r = ea.run(out, out / "tables", out / "figs", raw_dir, model="hgb", fset="set_A", figures=True)
    bd = r["breakdown"]
    total = bd[bd["dimension"] == "전체"].iloc[0]
    assert np.isclose(bd[bd["dimension"] == "자치구"]["error_share_pct"].sum(), 100)  # 자치구 분해는 전체 오차를 나눠 가짐
    assert np.isclose(bd[bd["dimension"] == "요일 구분"]["n"].sum(), total["n"])
    top = r["top10"]
    assert len(top) == 10 and top["절대오차"].is_monotonic_decreasing
    assert top.iloc[0]["대여소ID"] == SPIKE[0] and "급증" in top.iloc[0]["특이사항(자동)"]  # 주입한 급증일이 1위
    assert (r["over10"]["오차방향"] == "과대예측").all()
    assert all(f.exists() for f in r["figures"]) and len(r["figures"]) == 3


# =========================================================================== API parsing
def test_parse_response_shapes():
    p = parse_response('{"header":{"resultCode":"K0","resultMsg":"NORMAL_SERVICE"},'
                       '"body":{"totalCount":"2","pageNo":"1","numOfRows":"10","item":[{"a":"1"},{"a":"2"}]}}')
    assert p.total_count == 2 and len(p.items) == 2
    p = parse_response('{"response":{"header":{"resultCode":"00","resultMsg":"NORMAL SERVICE."},'
                       '"body":{"items":{"item":{"locdate":20240606}},"totalCount":1}}}')
    assert p.items == [{"locdate": 20240606}]
    p = parse_response('{"response":{"header":{"resultCode":"00"},"body":{"items":"","totalCount":0}}}')
    assert p.items == [] and p.total_count == 0
    p = parse_response("<response><header><resultCode>K0</resultCode></header><body><totalCount>1</totalCount>"
                       "<items><item><rntNocs>3</rntNocs></item></items></body></response>")
    assert p.items == [{"rntNocs": "3"}]
    gw = ("<OpenAPI_ServiceResponse><cmmMsgHeader><errMsg>SERVICE ERROR</errMsg><returnAuthMsg>{m}"
          "</returnAuthMsg><returnReasonCode>{c}</returnReasonCode></cmmMsgHeader></OpenAPI_ServiceResponse>")
    with pytest.raises(AuthError):
        parse_response(gw.format(m="SERVICE_KEY_IS_NOT_REGISTERED_ERROR", c="30"))
    with pytest.raises(QuotaExceededError):
        parse_response(gw.format(m="LIMITED_NUMBER_OF_SERVICE_REQUESTS_EXCEEDS_ERROR", c="22"))


def test_parse_district():
    assert fb.parse_district("서울특별시 구로구 디지털로 1") == "구로구"
    assert fb.parse_district(None, "서울 중구 세종대로 110") == "중구"
    assert fb.parse_station_no("108. 서교동 사거리") == "108"


# =========================================================================== collect / resume
class FakeClient:
    """서버 페이지 제한(server_cap)과 호출 한도(fail_after)를 흉내 내는 가짜 API."""

    def __init__(self, data: pd.DataFrame, server_cap: int, fail_after: int | None = None):
        self.data, self.server_cap, self.fail_after = data, server_cap, fail_after
        self.n_calls, self.budget = 0, None

    def get(self, op, params):
        if self.fail_after is not None and self.n_calls >= self.fail_after:
            raise QuotaExceededError("22", "LIMITED_NUMBER_OF_SERVICE_REQUESTS_EXCEEDS_ERROR")
        self.n_calls += 1
        lo, hi = params["fromCrtrYmd"], params["toCrtrYmd"]
        sub = self.data[(self.data["crtrYmd"] >= lo) & (self.data["crtrYmd"] <= hi)]
        size = min(int(params["numOfRows"]), self.server_cap)
        start = (int(params["pageNo"]) - 1) * size
        return ApiPage(items=sub.iloc[start:start + size].to_dict("records"), total_count=len(sub))


ZERO_DAY = "20240310"  # 미집계일: 대여소 격자는 오지만 전부 0


def _api_like(upto: str = "20240320") -> pd.DataFrame:
    data = _rentals()
    data = data[data["crtrYmd"] <= upto].reset_index(drop=True)
    data.loc[data["crtrYmd"] == ZERO_DAY, ["rntNocs", "rtnNocs"]] = "0"
    return data


def test_collect_resume_and_merge(tmp_path):
    data = _api_like()
    paths = fb.BikePaths(tmp_path)
    s, e = date(2024, 3, 1), date(2024, 3, 20)

    with pytest.raises(QuotaExceededError):  # 1차 실행: 도중에 한도 초과
        fb.collect(FakeClient(data, server_cap=25, fail_after=7), paths, s, e, 7, 100, False)
    second = FakeClient(data, server_cap=25)
    fb.collect(second, paths, s, e, 7, 100, False)  # 2차 실행: 이어받기
    total_pages = sum(-(-len(data[(data.crtrYmd >= a) & (data.crtrYmd <= b)]) // 25)
                      for a, b in (("20240301", "20240307"), ("20240308", "20240314"), ("20240315", "20240320")))
    assert second.n_calls == total_pages - 7  # 이미 받은 페이지는 다시 호출하지 않음

    third = FakeClient(data, server_cap=25)
    fb.collect(third, paths, s, e, 7, 100, False)
    assert third.n_calls == 0  # 완료 구간은 건너뜀

    state = fb.load_json(paths.state_json)
    assert state["chunks"]["20240308_20240314"]["zero_days"] == ["2024-03-10"]

    merged = fb.merge_pages(paths, table_dir=tmp_path / "tables")
    assert len(merged) == (data["crtrYmd"] != ZERO_DAY).sum()  # 합계 0 일자 제거
    assert pd.Timestamp(ZERO_DAY) not in set(merged["date"])
    assert not merged.duplicated(["station_id", "date"]).any()

    fourth = FakeClient(data, server_cap=25)  # 합계 0 구간만 다시 받기
    fb.collect(fourth, paths, s, e, 7, 100, True)
    assert fourth.n_calls == -(-len(data[(data.crtrYmd >= "20240308") & (data.crtrYmd <= "20240314")]) // 25)


def test_scan_availability_finds_gap(tmp_path):
    data = _api_like()
    data.loc[data["crtrYmd"].isin(["20240311", "20240312"]), "rntNocs"] = "0"  # 공백 10~12일
    info = fb.scan_availability(FakeClient(data, server_cap=1000), date(2024, 3, 1), date(2024, 3, 20), 3, True,
                                tmp_path / "avail.csv")
    assert [(b["start"], b["end"]) for b in info["blocks"]] == [("2024-03-01", "2024-03-09"), ("2024-03-13", "2024-03-20")]
