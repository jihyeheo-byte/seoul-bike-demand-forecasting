"""공공데이터포털(data.go.kr) OpenAPI 공통 클라이언트.

- .env 의 DATA_GO_KR_API_KEY 로딩 (Encoding 키 입력 시 자동 디코딩 → 이중 인코딩 방지)
- 재시도(지수 백오프), 호출 간 대기, 일일 호출 예산(CallBudget) 연동
- JSON / XML / 게이트웨이 오류 XML 응답을 모두 ApiPage 로 정규화
"""
from __future__ import annotations

import json
import os
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import requests

from utils.config import ENV_KEY_NAME, KST, PROJECT_ROOT
from utils.tools import load_json, save_json

OK_CODES = {"K0", "00", "0", "000", "INFO-000", "NORMAL_SERVICE", "NORMAL SERVICE", "NORMAL SERVICE."}
NODATA_CODES = {"03", "K3", "INFO-200", "NODATA_ERROR", "NO_DATA"}

# data.go.kr 게이트웨이 공통 오류 코드 (returnReasonCode)
GATEWAY_ERRORS = {
    "1": "APPLICATION_ERROR",
    "4": "HTTP_ERROR",
    "12": "NO_OPENAPI_SERVICE_ERROR (요청 주소 오류)",
    "20": "SERVICE_ACCESS_DENIED_ERROR (해당 API 활용신청/승인 필요)",
    "22": "LIMITED_NUMBER_OF_SERVICE_REQUESTS_EXCEEDS_ERROR (일일 트래픽 초과)",
    "30": "SERVICE_KEY_IS_NOT_REGISTERED_ERROR (키 미등록·승인 대기 또는 인코딩 문제)",
    "31": "DEADLINE_HAS_EXPIRED_ERROR (활용기간 만료)",
    "32": "UNREGISTERED_IP_ERROR",
    "99": "UNKNOWN_ERROR",
}


class ApiError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


class AuthError(ApiError):
    """키·승인 문제. 재시도해도 해결되지 않으므로 즉시 중단."""


class QuotaExceededError(ApiError):
    """일일 트래픽 초과 또는 로컬 호출 예산 소진. 체크포인트 저장 후 다음 날 재개."""


@dataclass
class ApiPage:
    items: list[dict[str, Any]]
    total_count: int
    page_no: int | None = None
    num_of_rows: int | None = None
    result_code: str = ""
    result_msg: str = ""
    raw_keys: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- key
def load_service_key(env_name: str = ENV_KEY_NAME) -> str:
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:  # python-dotenv 미설치 시 OS 환경변수만 사용
        pass
    key = (os.getenv(env_name) or "").strip().strip('"').strip("'")
    if not key:
        raise SystemExit(
            f"{env_name} 가 비어 있습니다. 프로젝트 루트의 .env.example 을 .env 로 복사하고 키를 입력하세요."
        )
    if "%" in key:  # Encoding 키 → requests 가 다시 인코딩하므로 먼저 디코딩
        key = unquote(key)
    return key


# --------------------------------------------------------------------------- budget
class CallBudget:
    """KST 날짜별 누적 호출 수를 파일에 기록해 여러 번 실행해도 일일 한도를 지킨다."""

    def __init__(self, path: Path, daily_limit: int):
        self.path = path
        self.daily_limit = daily_limit
        self.state: dict[str, int] = load_json(path, {}) or {}

    @staticmethod
    def today() -> str:
        return datetime.now(KST).strftime("%Y-%m-%d")

    @property
    def used_today(self) -> int:
        return int(self.state.get(self.today(), 0))

    @property
    def remaining(self) -> int:
        return max(self.daily_limit - self.used_today, 0)

    def check(self) -> None:
        if self.used_today >= self.daily_limit:
            raise QuotaExceededError(
                "LOCAL_BUDGET",
                f"오늘({self.today()}) 로컬 호출 예산 {self.daily_limit}건 소진. 내일 같은 명령으로 재개하세요.",
            )

    def add(self, n: int = 1) -> None:
        self.state[self.today()] = self.used_today + n
        save_json(self.state, self.path)


# --------------------------------------------------------------------------- parsing
def _coerce_items(node: Any) -> list[dict[str, Any]]:
    if node is None or node == "":
        return []
    if isinstance(node, list):
        return [x for x in node if isinstance(x, dict)]
    if isinstance(node, dict):
        if "item" in node:
            return _coerce_items(node["item"])
        return [node]
    return []


def _to_int(x: Any) -> int | None:
    try:
        return int(str(x).strip())
    except (TypeError, ValueError):
        return None


def _find_header_body(obj: Any) -> tuple[dict, dict]:
    if not isinstance(obj, dict):
        return {}, {}
    if "header" in obj or "body" in obj:
        return obj.get("header") or {}, obj.get("body") or {}
    for k in ("response", "Response", "result"):
        if k in obj:
            return _find_header_body(obj[k])
    return {}, obj  # 헤더 없는 평면 구조


def _check_result(code: str, msg: str) -> str:
    """'ok' | 'nodata' 반환, 그 외는 예외."""
    up = f"{code} {msg}".upper()
    if code in NODATA_CODES or "NODATA" in up or "NO_DATA" in up or "NO DATA" in up:
        return "nodata"
    if not code and not msg:
        return "ok"
    if {code, msg} & OK_CODES or code.startswith("K0"):
        return "ok"
    if code == "22" or "LIMITED_NUMBER" in up:
        raise QuotaExceededError(code, msg)
    if code in {"20", "30", "31", "32"} or "SERVICE_KEY" in up or "ACCESS_DENIED" in up:
        raise AuthError(code, msg)
    raise ApiError(code or "UNKNOWN", msg or "알 수 없는 결과 코드")


def _parse_json(payload: Any) -> ApiPage:
    header, body = _find_header_body(payload)
    code = str(header.get("resultCode", "")).strip()
    msg = str(header.get("resultMsg", "")).strip()
    status = _check_result(code, msg)
    items = [] if status == "nodata" else _coerce_items(body.get("item", body.get("items")))
    total = _to_int(body.get("totalCount"))
    return ApiPage(
        items=items,
        total_count=total if total is not None else len(items),
        page_no=_to_int(body.get("pageNo")),
        num_of_rows=_to_int(body.get("numOfRows")),
        result_code=code,
        result_msg=msg,
        raw_keys=sorted(body.keys()) if isinstance(body, dict) else [],
    )


def _parse_xml(text: str) -> ApiPage:
    root = ET.fromstring(text)
    # 게이트웨이 오류: <OpenAPI_ServiceResponse><cmmMsgHeader>...
    reason = root.findtext(".//returnReasonCode")
    if reason is not None:
        auth_msg = root.findtext(".//returnAuthMsg") or ""
        code = reason.strip()
        msg = f"{auth_msg} - {GATEWAY_ERRORS.get(code, '')}".strip(" -")
        _check_result(code, msg)  # 항상 예외 발생
        raise ApiError(code, msg)
    code = (root.findtext(".//resultCode") or "").strip()
    msg = (root.findtext(".//resultMsg") or "").strip()
    status = _check_result(code, msg)
    items: list[dict[str, Any]] = []
    if status == "ok":
        for el in root.iter("item"):
            children = list(el)
            if children:
                items.append({c.tag: (c.text or "").strip() for c in children})
    total = _to_int(root.findtext(".//totalCount"))
    return ApiPage(
        items=items,
        total_count=total if total is not None else len(items),
        page_no=_to_int(root.findtext(".//pageNo")),
        num_of_rows=_to_int(root.findtext(".//numOfRows")),
        result_code=code,
        result_msg=msg,
    )


def parse_response(text: str) -> ApiPage:
    text = (text or "").strip()
    if not text:
        raise ApiError("EMPTY", "빈 응답")
    if text[0] in "{[":
        return _parse_json(json.loads(text))
    if text.startswith("<"):
        return _parse_xml(text)
    upper = text.upper()
    if "UNAUTHORIZED" in upper or "SERVICE_KEY" in upper:
        raise AuthError("AUTH", text[:200])
    if "LIMIT" in upper and "EXCEED" in upper:
        raise QuotaExceededError("QUOTA", text[:200])
    raise ApiError("UNPARSEABLE", text[:300])


# --------------------------------------------------------------------------- client
class DataGoKrClient:
    def __init__(
        self,
        base_url: str,
        service_key: str,
        *,
        budget: CallBudget | None = None,
        timeout: float = 30.0,
        max_retries: int = 4,
        sleep_sec: float = 0.3,
        logger=None,
    ):
        self.base_url = base_url.rstrip("/")
        self.service_key = service_key
        self.budget = budget
        self.timeout = timeout
        self.max_retries = max_retries
        self.sleep_sec = sleep_sec
        self.logger = logger
        self.n_calls = 0
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "research-client/1.0", "Accept": "application/json"})

    def _log(self, msg: str) -> None:
        if self.logger:
            self.logger.warning(msg)

    def get(self, operation: str, params: dict[str, Any]) -> ApiPage:
        url = f"{self.base_url}{operation}"
        query = {"serviceKey": self.service_key, **params}
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            if self.budget:
                self.budget.check()
            if attempt:
                time.sleep(min(2**attempt, 30))
            try:
                resp = self.session.get(url, params=query, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as e:
                last_err = e
                self._log(f"네트워크 오류({type(e).__name__}) 재시도 {attempt + 1}/{self.max_retries}")
                continue
            finally:
                time.sleep(self.sleep_sec)
            self.n_calls += 1
            if self.budget:
                self.budget.add()

            if resp.status_code == 429:
                last_err = QuotaExceededError("HTTP429", resp.text[:200])
                self._log("HTTP 429 (요청 과다) - 대기 후 재시도")
                continue
            if resp.status_code in (401, 403):
                raise AuthError(f"HTTP{resp.status_code}", resp.text[:300])
            if resp.status_code >= 500:
                last_err = ApiError(f"HTTP{resp.status_code}", resp.text[:300])
                self._log(f"서버 오류 HTTP {resp.status_code} - 재시도 {attempt + 1}/{self.max_retries}")
                continue
            resp.encoding = resp.encoding or "utf-8"
            try:
                return parse_response(resp.text)
            except (AuthError, QuotaExceededError):
                raise
            except ApiError as e:
                if e.code in ("EMPTY", "UNPARSEABLE"):
                    last_err = e
                    self._log(f"응답 파싱 실패 - 재시도: {e}")
                    continue
                raise
        if isinstance(last_err, ApiError):
            raise last_err
        raise ApiError("NETWORK", f"재시도 {self.max_retries}회 실패: {last_err}")
