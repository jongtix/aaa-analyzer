"""국내 SPLIT 판정 관측 테스트 — 경고 로그·카운터·중복 억제 (SPEC-ANALYZER-SPLITFIX-001 M3).

REQ-ASF-020/021, AC-ASF-011·012·016. 카운터는 테스트마다 격리 레지스트리를 주입하고
중복 억제 상태를 초기화한다. analyzer 로거는 `propagate=False`라 `caplog` 핸들러를
로거에 직접 붙인다.
"""

import inspect
from collections.abc import Callable, Iterator
from datetime import date

import pandas as pd
import pytest
from prometheus_client import REGISTRY, CollectorRegistry

from analyzer.data import split
from analyzer.data.adjustment import adjust_prices
from analyzer.data.models import TradingCalendar

_METRIC = "aaa_analyzer_split_adjustment_total"
_OUTCOMES = ("applied", "skipped_no_step", "skipped_not_resumed", "skipped_no_reference")


@pytest.fixture
def registry() -> Iterator[CollectorRegistry]:
    split.reset_split_observability()
    isolated = CollectorRegistry()
    split.configure_split_metrics(isolated)
    yield isolated
    split.reset_split_observability()


@pytest.fixture
def warnings(caplog: pytest.LogCaptureFixture) -> Iterator[Callable[[], list[str]]]:
    """지금까지 split 로거가 남긴 메시지를 돌려주는 함수."""
    split.logger.addHandler(caplog.handler)
    yield lambda: [r.getMessage() for r in caplog.records if r.name == split.__name__]
    split.logger.removeHandler(caplog.handler)


def _counts(registry: CollectorRegistry) -> dict[str, float]:
    return {
        outcome: registry.get_sample_value(_METRIC, {"outcome": outcome}) or 0.0
        for outcome in _OUTCOMES
    }


def _frame(rows: list[tuple[date, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trade_date": [row[0] for row in rows],
            "close_price": [row[1] for row in rows],
            "volume": [row[2] for row in rows],
        }
    )


def _events(
    *events: tuple[date, float], subtypes: tuple[str | None, ...] | None = None
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "stock_code": ["000000"] * len(events),
            "event_type": ["SPLIT"] * len(events),
            "event_date": [event[0] for event in events],
            "stock_rate": [event[1] for event in events],
            "event_subtype": list(subtypes or [f"subtype-{i}" for i in range(len(events))]),
        }
    )


def _adjust(
    df: pd.DataFrame, events: pd.DataFrame, as_of_date: date, calendar_code: str = "KRX"
) -> pd.DataFrame:
    calendar = TradingCalendar(calendar_code=calendar_code, trading_days=frozenset())
    return adjust_prices(df, events, as_of_date=as_of_date, calendar=calendar)


_Input = tuple[pd.DataFrame, pd.DataFrame, date]


def _applied_input() -> _Input:
    """AC-ASF-001 모양."""
    df = _frame(
        [
            (date(2018, 4, 27), 2_650_000.0, 1000),
            (date(2018, 5, 2), 2_650_000.0, 0),
            (date(2018, 5, 4), 53_000.0, 50_000),
        ]
    )
    return df, _events((date(2018, 5, 2), 50.0)), date(2018, 5, 4)


def _no_step_input() -> _Input:
    """AC-ASF-002 모양."""
    df = _frame(
        [
            (date(2000, 4, 20), 294_000.0, 100),
            (date(2000, 4, 21), 302_000.0, 100),
        ]
    )
    return df, _events((date(2000, 4, 21), 10.0)), date(2000, 4, 21)


def _not_resumed_input() -> _Input:
    """AC-ASF-005(a) 모양."""
    df = _frame(
        [
            (date(2026, 12, 9), 1000.0, 100),
            (date(2026, 12, 10), 1000.0, 0),
        ]
    )
    return df, _events((date(2026, 12, 10), 0.2)), date(2026, 12, 11)


def _no_reference_input() -> _Input:
    """AC-ASF-007(a) 모양."""
    df = _frame(
        [
            (date(2018, 4, 27), 2_650_000.0, 0),
            (date(2018, 5, 4), 53_000.0, 50_000),
        ]
    )
    return df, _events((date(2018, 5, 2), 50.0)), date(2018, 5, 4)


def _call(case: _Input, calendar_code: str = "KRX") -> pd.DataFrame:
    df, events, as_of_date = case
    return _adjust(df, events, as_of_date, calendar_code)


class TestAcAsf011WarningLog:
    def test_each_skip_is_warned_once_with_its_fields(self, registry, warnings):
        for _ in range(3):
            _call(_no_step_input())
        _call(_not_resumed_input())

        messages = warnings()
        no_step = [m for m in messages if "outcome=skipped_no_step" in m]
        not_resumed = [m for m in messages if "outcome=skipped_not_resumed" in m]
        assert len(messages) == 2
        assert len(no_step) == 1
        assert len(not_resumed) == 1
        for field in (
            "stock_code=000000",
            "event_date=2000-04-21",
            "event_subtype=subtype-0",
            "stock_rate=10.0",
            "group_size=1",
            "r_g=10.0",
            "q=0.97",
            "b=2000-04-21",
            "p=2000-04-20",
        ):
            assert field in no_step[0]
        for field in (
            "stock_code=000000",
            "event_date=2026-12-10",
            "event_subtype=subtype-0",
            "stock_rate=0.2",
            "group_size=1",
            "r_g=0.2",
            "q=None",
            "b=None",
            "p=None",
        ):
            assert field in not_resumed[0]

    def test_applied_event_is_not_warned(self, registry, warnings):
        _call(_applied_input())

        assert warnings() == []

    def test_missing_subtype_is_deduplicated_as_one_key(self, registry, warnings):
        df, _, as_of_date = _no_step_input()

        for _ in range(2):
            events = _events((date(2000, 4, 21), 10.0), subtypes=(None,))
            _adjust(df, events, as_of_date)

        assert len(warnings()) == 1
        assert _counts(registry)["skipped_no_step"] == 1.0


class TestAcAsf012Counter:
    def test_each_outcome_is_counted_once_per_event(self, registry):
        global_before = {
            outcome: REGISTRY.get_sample_value(_METRIC, {"outcome": outcome})
            for outcome in _OUTCOMES
        }

        for case in (
            _applied_input(),
            _no_step_input(),
            _not_resumed_input(),
            _no_reference_input(),
        ):
            _call(case)
            _call(case)

        assert _counts(registry) == dict.fromkeys(_OUTCOMES, 1.0)

        _call(_applied_input(), calendar_code="NYSE")

        assert _counts(registry) == dict.fromkeys(_OUTCOMES, 1.0)
        assert global_before == {
            outcome: REGISTRY.get_sample_value(_METRIC, {"outcome": outcome})
            for outcome in _OUTCOMES
        }

    def test_overseas_input_is_neither_logged_nor_counted(self, registry, warnings):
        for case in (_applied_input(), _no_step_input(), _not_resumed_input()):
            _call(case, calendar_code="NYSE")

        assert warnings() == []
        assert _counts(registry) == dict.fromkeys(_OUTCOMES, 0.0)

    def test_default_registry_is_registered_once_across_resets(self):
        split.reset_split_observability()
        before = REGISTRY.get_sample_value(_METRIC, {"outcome": "applied"}) or 0.0

        _call(_applied_input())
        split.reset_split_observability()
        _call(_applied_input())

        assert REGISTRY.get_sample_value(_METRIC, {"outcome": "applied"}) == before + 2.0
        split.reset_split_observability()

    def test_handler_signature_is_unchanged(self):
        assert list(inspect.signature(split.adjust_split).parameters) == [
            "df",
            "events",
            "as_of_date",
            "calendar",
        ]


def _group_rows(close_at_boundary: float = 100.0) -> pd.DataFrame:
    return _frame(
        [
            (date(2024, 3, 4), 1000.0, 100),
            (date(2024, 3, 5), 1000.0, 0),
            (date(2024, 3, 6), 1000.0, 0),
            (date(2024, 3, 7), close_at_boundary, 1000),
            (date(2024, 3, 8), 98.0, 1000),
        ]
    )


_D2, _D3, _D5 = date(2024, 3, 5), date(2024, 3, 6), date(2024, 3, 8)


class TestAcAsf016SameBoundaryGroup:
    @pytest.mark.parametrize("second_event_date", [_D2, _D3], ids=["same-date", "same-halt"])
    def test_group_is_applied_with_the_product_rate(self, registry, warnings, second_event_date):
        events = _events((_D2, 2.0), (second_event_date, 5.0))

        result = _adjust(_group_rows(), events, _D5)

        assert result["close_price"].tolist() == pytest.approx([100.0, 100.0, 100.0, 100.0, 98.0])
        assert result["volume"].tolist() == pytest.approx([1000.0, 0.0, 0.0, 1000.0, 1000.0])
        assert _counts(registry)["applied"] == 2.0
        assert warnings() == []

    def test_group_without_matching_step_is_skipped_per_subtype(self, registry, warnings):
        df = _group_rows(close_at_boundary=200.0)

        result = _adjust(df, _events((_D2, 2.0), (_D2, 5.0)), _D5)

        messages = warnings()
        pd.testing.assert_frame_equal(result, df)
        assert _counts(registry)["skipped_no_step"] == 2.0
        assert len(messages) == 2
        assert all("outcome=skipped_no_step" in m and "group_size=2" in m for m in messages)
        assert "event_subtype=subtype-0" in messages[0]
        assert "event_subtype=subtype-1" in messages[1]

    def test_member_with_invalid_rate_invalidates_the_group(self, registry, warnings):
        """(라) 음수 두 개의 곱(10)은 단계와 맞아 보여도 구성원이 무효다."""
        df = _group_rows()

        result = _adjust(df, _events((_D2, -2.0), (_D2, -5.0)), _D5)

        messages = warnings()
        pd.testing.assert_frame_equal(result, df)
        assert _counts(registry)["skipped_no_reference"] == 2.0
        assert len(messages) == 2
        assert all("outcome=skipped_no_reference" in m for m in messages)

    def test_not_resumed_member_stays_out_of_the_group(self, registry, warnings):
        """§D.1: 미재개 이벤트는 `B`가 없으므로 묶음에 들지 않는다."""
        events = _events((_D2, 10.0), (date(2024, 3, 11), 2.0))

        result = _adjust(_group_rows(), events, date(2024, 3, 11))

        assert result["close_price"].iloc[0] == pytest.approx(100.0)
        assert _counts(registry)["applied"] == 1.0
        assert _counts(registry)["skipped_not_resumed"] == 1.0
