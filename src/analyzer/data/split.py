"""SPLIT 이벤트 조정 핸들러 — 배율(stock_rate) 기반 가격/거래량 소급 조정.

SPEC-ANALYZER-DATA-001 REQ-AD-020/021/022: `HANDLER_REGISTRY`에 `"SPLIT"`으로
등록되는 조정 핸들러다(REQ-AD-041 확장 지점을 통해 배선 — `adjustment.py`의
디스패치 로직 자체는 건드리지 않는다). 정배분할(`stock_rate >= 1`)과
병합/역병합(`stock_rate < 1`) 모두 **동일한 공식**을 방향과 무관하게 적용한다
(REQ-AD-022) — `price_adjusted = price_raw / stock_rate`,
`volume_adjusted = volume_raw * stock_rate`. 한 종목에 이벤트가 여러 건이면
(REQ-AD-021) 각 행에 해당하는 배율을 모두 누적곱한다.

as-of 컷오프(REQ-AD-040)는 이 핸들러 스스로 책임진다: `event_date`가
`as_of_date` 이하(포함)인 이벤트만 반영 대상으로 삼는다.

해외와 국내는 "어느 이벤트를 어느 날짜 앞의 행에 적용하는가"가 다르다.

- 해외: `event_date`가 분할 반영 첫날이므로 `trade_date < event_date`에 적용한다.
- 국내(SPEC-ANALYZER-SPLITFIX-001): `event_date`는 KIS 기준일(record_date)이라
  거래 재개일이 아니고, 원주가가 이미 분할을 반영한 구간도 있다. 따라서
  `event_date` 이후 첫 거래량>0 거래일(`B`)을 경계로 삼고, 직전 거래일(`P`)과의
  종가 비율이 배율과 맞을 때만 적용한다(`judge_domestic_splits`). 판정 결과는
  DB에 저장하지 않고 로그와 카운터로만 남긴다(ADR-016).
"""

import math
from bisect import bisect_left
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Any

import pandas as pd
from prometheus_client import REGISTRY, CollectorRegistry, Counter

from analyzer.common.logging import get_logger
from analyzer.data.adjustment import register_handler
from analyzer.data.models import DOMESTIC_CALENDAR_CODES, TradingCalendar

logger = get_logger(__name__)

_PRICE_COLUMN_SUFFIX = "_price"

# @MX:NOTE: [AUTO] 가격 단계 허용 오차 `|ln q - ln r_G| <= T` — `q/r_G`가 약 0.667~1.5
# @MX:SPEC: SPEC-ANALYZER-SPLITFIX-001 REQ-ASF-002/031 (OD-1)
STEP_TOLERANCE = math.log(1.5)

SPLIT_ADJUSTMENT_TOTAL_NAME = "aaa_analyzer_split_adjustment_total"


class SplitOutcome(StrEnum):
    """국내 SPLIT 이벤트의 판정 결과(REQ-ASF-001)."""

    APPLIED = "applied"
    SKIPPED_NO_STEP = "skipped_no_step"
    SKIPPED_NOT_RESUMED = "skipped_not_resumed"
    SKIPPED_NO_REFERENCE = "skipped_no_reference"


@dataclass(frozen=True, slots=True)
class SplitDecision:
    """국내 SPLIT 이벤트 1건의 판정과 그 근거 값."""

    stock_code: str | None
    event_date: date
    event_subtype: str | None
    stock_rate: float
    outcome: SplitOutcome
    group_size: int
    group_rate: float  # `r_G` — 같은 `B`를 공유하는 이벤트 배율의 곱
    boundary_date: date | None = None  # `B`
    reference_date: date | None = None  # `P`
    price_ratio: float | None = None  # `q = close(P) / close(B)`
    step_distance: float | None = None  # `|ln q - ln r_G|`


def _as_float(value: Any) -> float:
    """결측(None/NaN/NA)은 NaN으로, 그 외는 float으로 바꾼다."""
    if value is None or pd.isna(value):
        return math.nan
    return float(value)


def _as_optional_str(value: Any) -> str | None:
    return None if value is None or pd.isna(value) else str(value)


def _is_valid(value: float) -> bool:
    """판정 값은 양의 유한수여야 한다(0·음수·결측·무한대는 무효)."""
    return math.isfinite(value) and value > 0


def judge_domestic_splits(
    df: pd.DataFrame, events: pd.DataFrame, as_of_date: date
) -> list[SplitDecision]:
    """`event_date <= as_of_date`인 국내 SPLIT 이벤트를 하나씩 판정한다.

    `trade_date <= as_of_date`인 행만 보며(REQ-ASF-006), 입력을 바꾸지 않고 로그나
    카운터도 남기지 않는다. 같은 `B`를 갖는 이벤트는 배율 곱으로 한 번에 판정한다.
    """
    applicable = events.loc[events["event_date"] <= as_of_date]
    if applicable.empty:
        return []

    traded = df.loc[
        (df["trade_date"] <= as_of_date) & (df["volume"] > 0), ["trade_date", "close_price"]
    ].sort_values("trade_date")
    dates = traded["trade_date"].tolist()
    closes = traded["close_price"].tolist()

    # 키는 `dates`에서 `B`의 위치다. `len(dates)`면 재개 거래일이 아직 없다.
    groups: dict[int, list[dict]] = {}
    for event in applicable.to_dict("records"):
        groups.setdefault(bisect_left(dates, event["event_date"]), []).append(event)

    decisions: list[SplitDecision] = []
    for position, members in groups.items():
        rates = [_as_float(member["stock_rate"]) for member in members]

        if position == len(dates):
            decisions.extend(
                _decision(member, rate, SplitOutcome.SKIPPED_NOT_RESUMED, 1, rate)
                for member, rate in zip(members, rates, strict=True)
            )
            continue

        group_rate = math.prod(rates)
        reference_date = dates[position - 1] if position else None
        close_before = _as_float(closes[position - 1]) if position else math.nan
        close_at = _as_float(closes[position])

        ratio = distance = None
        if _is_valid(close_before) and _is_valid(close_at):
            ratio = close_before / close_at

        # 구성원 `r`도 따로 검사한다 — 음수 두 개의 곱은 `r_G`만 보면 유효해 보인다.
        if ratio is None or not all(_is_valid(value) for value in (*rates, group_rate)):
            outcome = SplitOutcome.SKIPPED_NO_REFERENCE
        else:
            distance = abs(math.log(ratio) - math.log(group_rate))
            outcome = (
                SplitOutcome.APPLIED if distance <= STEP_TOLERANCE else SplitOutcome.SKIPPED_NO_STEP
            )

        decisions.extend(
            _decision(
                member,
                rate,
                outcome,
                len(members),
                group_rate,
                boundary_date=dates[position],
                reference_date=reference_date,
                price_ratio=ratio,
                step_distance=distance,
            )
            for member, rate in zip(members, rates, strict=True)
        )

    return decisions


def _decision(
    event: dict,
    stock_rate: float,
    outcome: SplitOutcome,
    group_size: int,
    group_rate: float,
    *,
    boundary_date: date | None = None,
    reference_date: date | None = None,
    price_ratio: float | None = None,
    step_distance: float | None = None,
) -> SplitDecision:
    return SplitDecision(
        stock_code=_as_optional_str(event.get("stock_code")),
        event_date=event["event_date"],
        event_subtype=_as_optional_str(event.get("event_subtype")),
        stock_rate=stock_rate,
        outcome=outcome,
        group_size=group_size,
        group_rate=group_rate,
        boundary_date=boundary_date,
        reference_date=reference_date,
        price_ratio=price_ratio,
        step_distance=step_distance,
    )


# --- 관측(REQ-ASF-020/021) ---------------------------------------------------
# 핸들러 시그니처(DATA-001 `EventHandler`)를 바꾸지 않으려고 계측과 중복 억제
# 상태를 모듈에 둔다. 전역 레지스트리 카운터는 첫 국내 판정 때 한 번만 만든다.

_default_counter: Counter | None = None
_injected_counter: Counter | None = None
_reported: set[tuple[str | None, date, str | None, SplitOutcome]] = set()


def _new_counter(registry: CollectorRegistry) -> Counter:
    return Counter(
        SPLIT_ADJUSTMENT_TOTAL_NAME,
        "국내 SPLIT 조정 판정 결과(outcome 레이블)",
        ["outcome"],
        registry=registry,
    )


def configure_split_metrics(registry: CollectorRegistry) -> None:
    """테스트용: 카운터를 격리 레지스트리에 새로 바인딩한다."""
    global _injected_counter
    _injected_counter = _new_counter(registry)


def reset_split_observability() -> None:
    """테스트용: 중복 억제 상태를 비우고 주입한 카운터를 해제한다."""
    global _injected_counter
    _injected_counter = None
    _reported.clear()


def _split_counter() -> Counter:
    global _default_counter
    if _injected_counter is not None:
        return _injected_counter
    if _default_counter is None:
        _default_counter = _new_counter(REGISTRY)
    return _default_counter


def _record(decision: SplitDecision) -> None:
    """(종목, `event_date`, `event_subtype`, 결과)당 프로세스에서 한 번만 남긴다."""
    key = (decision.stock_code, decision.event_date, decision.event_subtype, decision.outcome)
    if key in _reported:
        return
    _reported.add(key)
    _split_counter().labels(outcome=decision.outcome.value).inc()

    if decision.outcome is SplitOutcome.APPLIED:
        return
    logger.warning(
        "SPLIT 조정 skip: stock_code=%s event_date=%s event_subtype=%s stock_rate=%s "
        "outcome=%s group_size=%d r_g=%s q=%s b=%s p=%s",
        decision.stock_code,
        decision.event_date,
        decision.event_subtype,
        decision.stock_rate,
        decision.outcome.value,
        decision.group_size,
        decision.group_rate,
        decision.price_ratio,
        decision.boundary_date,
        decision.reference_date,
    )


# --- 조정 ----------------------------------------------------------------------


def _apply_splits(df: pd.DataFrame, splits: Iterable[tuple[date, float]]) -> pd.DataFrame:
    """각 `(경계일, 배율)`을 `trade_date < 경계일`인 행에 누적 적용한다."""
    multiplier = pd.Series(1.0, index=df.index)
    for boundary_date, stock_rate in splits:
        multiplier.loc[df["trade_date"] < boundary_date] *= stock_rate

    if (multiplier == 1.0).all():
        return df

    df = df.copy()
    price_columns = [c for c in df.columns if c.endswith(_PRICE_COLUMN_SUFFIX)]
    for col in price_columns:
        df[col] = df[col] / multiplier
    if "volume" in df.columns:
        df["volume"] = df["volume"] * multiplier

    return df


@register_handler("SPLIT")
def adjust_split(
    df: pd.DataFrame,
    events: pd.DataFrame,
    as_of_date: date,
    calendar: TradingCalendar,
) -> pd.DataFrame:
    """`events`(이미 `event_type == "SPLIT"`으로 필터링된 부분집합)를 `df`에 적용한다."""
    if events.empty:
        return df

    if calendar.calendar_code not in DOMESTIC_CALENDAR_CODES:
        applicable = events.loc[events["event_date"] <= as_of_date]
        return _apply_splits(
            df, zip(applicable["event_date"], applicable["stock_rate"], strict=True)
        )

    decisions = judge_domestic_splits(df, events, as_of_date)
    for decision in decisions:
        _record(decision)

    return _apply_splits(
        df,
        [
            (d.boundary_date, d.stock_rate)
            for d in decisions
            if d.outcome is SplitOutcome.APPLIED and d.boundary_date is not None
        ],
    )
