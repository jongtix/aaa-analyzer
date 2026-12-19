"""국내 SPLIT 조정 테스트 (SPEC-ANALYZER-SPLITFIX-001).

국내(KRX) 경로는 기준일(`event_date`) 이후 첫 거래량>0 거래일을 경계로 쓰고,
`stock_rate`와 맞는 가격 단계가 관측될 때만 조정한다. 픽스처는 합성값이며 조사에서
관측한 가격 모양을 본뜬 것이다. 호출은 `adjust_prices` 경유로 한다(디스패치 우회 금지).
"""

import math
from datetime import date

import pandas as pd
import pytest

from analyzer.data.adjustment import HANDLER_REGISTRY, adjust_prices
from analyzer.data.models import TradingCalendar
from analyzer.data.split import STEP_TOLERANCE, adjust_split

_STOCK_CODE = "000000"


def _domestic_calendar() -> TradingCalendar:
    return TradingCalendar(calendar_code="KRX", trading_days=frozenset())


def _frame(rows: list[tuple[date, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trade_date": [row[0] for row in rows],
            "close_price": [row[1] for row in rows],
            "volume": [row[2] for row in rows],
        }
    )


def _events(*events: tuple[date, float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "stock_code": [_STOCK_CODE] * len(events),
            "event_type": ["SPLIT"] * len(events),
            "event_date": [event[0] for event in events],
            "stock_rate": [event[1] for event in events],
            "event_subtype": [f"subtype-{index}" for index in range(len(events))],
        }
    )


def _adjust(df: pd.DataFrame, events: pd.DataFrame, as_of_date: date) -> pd.DataFrame:
    return adjust_prices(df, events, as_of_date=as_of_date, calendar=_domestic_calendar())


class TestHandlerUnderTest:
    def test_split_handler_is_registered(self):
        assert HANDLER_REGISTRY["SPLIT"] is adjust_split


class TestAcAsf001PlaceholderRowsAreAdjusted:
    """AC-ASF-001: 삼성전자형 — 거래 재개일이 기준일보다 뒤인 분할."""

    def test_rows_before_resumption_day_are_adjusted(self):
        df = _frame(
            [
                (date(2018, 4, 26), 2_600_000.0, 1000),
                (date(2018, 4, 27), 2_650_000.0, 1000),
                (date(2018, 5, 2), 2_650_000.0, 0),
                (date(2018, 5, 3), 2_650_000.0, 0),
                (date(2018, 5, 4), 53_000.0, 50_000),
                (date(2018, 5, 8), 52_500.0, 40_000),
            ]
        )

        result = _adjust(df, _events((date(2018, 5, 2), 50.0)), date(2018, 5, 8))

        assert result["close_price"].tolist() == pytest.approx(
            [52_000.0, 53_000.0, 53_000.0, 53_000.0, 53_000.0, 52_500.0]
        )
        assert result["volume"].tolist() == pytest.approx([50_000, 50_000, 0, 0, 50_000, 40_000])


class TestAcAsf002AlreadyReflectedSplitIsNotAdjusted:
    """AC-ASF-002: SK텔레콤형 — 원주가에 분할 단계가 없는 이벤트."""

    def test_series_without_price_step_is_left_as_is(self):
        df = _frame(
            [
                (date(2000, 4, 19), 290_000.0, 100),
                (date(2000, 4, 20), 294_000.0, 100),
                (date(2000, 4, 21), 302_000.0, 100),
                (date(2000, 4, 24), 305_000.0, 100),
            ]
        )

        result = _adjust(df, _events((date(2000, 4, 21), 10.0)), date(2000, 4, 24))

        pd.testing.assert_frame_equal(result, df)


class TestAcAsf003RegressionInvariant:
    """AC-ASF-003: 단일 이벤트 `B == E`, 이벤트 없는 종목, 결정성."""

    def _single_event_input(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        df = _frame(
            [
                (date(2024, 5, 30), 1000.0, 10),
                (date(2024, 5, 31), 1000.0, 10),
                (date(2024, 6, 3), 500.0, 20),
                (date(2024, 6, 4), 505.0, 20),
            ]
        )
        return df, _events((date(2024, 6, 3), 2.0))

    def test_resumption_on_event_date_matches_current_formula(self):
        df, events = self._single_event_input()

        result = _adjust(df, events, date(2024, 6, 4))

        expected = _frame(
            [
                (date(2024, 5, 30), 500.0, 20),
                (date(2024, 5, 31), 500.0, 20),
                (date(2024, 6, 3), 500.0, 20),
                (date(2024, 6, 4), 505.0, 20),
            ]
        )
        pd.testing.assert_frame_equal(result, expected, check_dtype=False)

    def test_stock_without_split_events_is_unchanged(self):
        df, _ = self._single_event_input()
        no_events = _events((date(2024, 6, 3), 2.0)).iloc[0:0]

        result = _adjust(df, no_events, date(2024, 6, 4))

        pd.testing.assert_frame_equal(result, df)

    def test_same_input_gives_same_output_and_input_is_not_mutated(self):
        df, events = self._single_event_input()
        original = df.copy()

        first = _adjust(df, events, date(2024, 6, 4))
        second = _adjust(df, events, date(2024, 6, 4))

        pd.testing.assert_frame_equal(first, second)
        pd.testing.assert_frame_equal(df, original)


class TestAcAsf004Tolerance:
    """AC-ASF-004: `|ln q - ln r| <= T` 경계. 분할(r=5)과 병합(r=0.2) 모두."""

    @staticmethod
    def _step_input(stock_rate: float, ratio: float) -> tuple[pd.DataFrame, pd.DataFrame]:
        df = _frame(
            [
                (date(2024, 5, 31), 1000.0 * ratio, 100),
                (date(2024, 6, 3), 1000.0, 100),
            ]
        )
        return df, _events((date(2024, 6, 3), stock_rate))

    def test_provisional_tolerance_is_log_one_and_a_half(self):
        assert STEP_TOLERANCE == pytest.approx(math.log(1.5))

    @pytest.mark.parametrize(
        ("stock_rate", "ratio"),
        [
            (5.0, 1.25),
            (5.0, 0.8),
            (5.0, 1.0),
            (5.0, 5 * 1.55),
            (5.0, 5 / 1.55),
            (0.2, 0.8),
            (0.2, 1.25),
            (0.2, 1.0),
            (0.2, 0.2 * 1.55),
            (0.2, 0.2 / 1.55),
        ],
    )
    def test_no_step_or_out_of_range_is_skipped(self, stock_rate, ratio):
        df, events = self._step_input(stock_rate, ratio)

        result = _adjust(df, events, date(2024, 6, 3))

        pd.testing.assert_frame_equal(result, df)

    @pytest.mark.parametrize(
        ("stock_rate", "ratio"),
        [
            (5.0, 5 * 1.45),
            (5.0, 5 / 1.45),
            (0.2, 0.2 * 1.45),
            (0.2, 0.2 / 1.45),
        ],
    )
    def test_ratio_inside_tolerance_is_applied(self, stock_rate, ratio):
        df, events = self._step_input(stock_rate, ratio)

        result = _adjust(df, events, date(2024, 6, 3))

        assert result["close_price"].iloc[0] == pytest.approx(1000.0 * ratio / stock_rate)
        assert result["volume"].iloc[0] == pytest.approx(100 * stock_rate)
        assert result["close_price"].iloc[1] == pytest.approx(1000.0)


def _not_yet_resumed_input() -> tuple[pd.DataFrame, pd.DataFrame]:
    df = _frame(
        [
            (date(2026, 12, 8), 1000.0, 100),
            (date(2026, 12, 9), 1000.0, 100),
            (date(2026, 12, 10), 1000.0, 0),
            (date(2026, 12, 11), 1000.0, 0),
            (date(2026, 12, 15), 5000.0, 20),
        ]
    )
    return df, _events((date(2026, 12, 10), 0.2))


class TestAcAsf005NotResumedThenApplied:
    """AC-ASF-005: 거래 재개 전에는 적용하지 않고, 재개 후에 적용한다."""

    def test_before_resumption_nothing_is_adjusted(self):
        df, events = _not_yet_resumed_input()

        result = _adjust(df, events, date(2026, 12, 11))

        pd.testing.assert_frame_equal(result, df)

    def test_after_resumption_rows_before_boundary_are_adjusted(self):
        df, events = _not_yet_resumed_input()

        result = _adjust(df, events, date(2026, 12, 15))

        assert result["close_price"].tolist() == pytest.approx(
            [5000.0, 5000.0, 5000.0, 5000.0, 5000.0]
        )
        assert result["volume"].tolist() == pytest.approx([20.0, 20.0, 0.0, 0.0, 20.0])


class TestAcAsf006PointInTime:
    """AC-ASF-006: 판정은 `as_of_date` 이후 행을 보지 않는다."""

    def test_rows_after_as_of_date_do_not_change_the_decision(self):
        df, events = _not_yet_resumed_input()
        truncated = df.iloc[:-1]

        with_future = _adjust(df, events, date(2026, 12, 11))
        without_future = _adjust(truncated, events, date(2026, 12, 11))

        pd.testing.assert_frame_equal(with_future.iloc[:-1], without_future)
        pd.testing.assert_frame_equal(without_future, truncated)

    def test_event_after_as_of_date_is_never_applied(self):
        df, _ = _not_yet_resumed_input()

        result = _adjust(df, _events((date(2026, 12, 20), 0.2)), date(2026, 12, 15))

        pd.testing.assert_frame_equal(result, df)


class TestAcAsf007NoReference:
    """AC-ASF-007: 기준 거래일이 없거나 판정 값이 유효하지 않으면 적용하지 않는다."""

    @staticmethod
    def _rows(
        before_volume: float = 1000,
        close_before: float = 2_650_000.0,
        close_at: float = 53_000.0,
    ) -> pd.DataFrame:
        return _frame(
            [
                (date(2018, 4, 27), close_before, before_volume),
                (date(2018, 5, 2), 2_650_000.0, 0),
                (date(2018, 5, 4), close_at, 50_000),
            ]
        )

    @pytest.mark.parametrize(
        ("case", "stock_rate"),
        [
            ("no-traded-row-before-event", 50.0),
            ("no-row-before-event", 50.0),
            ("zero-close-before", 50.0),
            ("missing-close-at-boundary", 50.0),
            ("zero-rate", 0.0),
            ("missing-rate", float("nan")),
        ],
    )
    def test_invalid_reference_leaves_input_unchanged(self, case, stock_rate):
        df = {
            "no-traded-row-before-event": self._rows(before_volume=0),
            "no-row-before-event": self._rows().iloc[2:],
            "zero-close-before": self._rows(close_before=0.0),
            "missing-close-at-boundary": self._rows(close_at=float("nan")),
            "zero-rate": self._rows(),
            "missing-rate": self._rows(),
        }[case]

        result = _adjust(df, _events((date(2018, 5, 2), stock_rate)), date(2018, 5, 4))

        pd.testing.assert_frame_equal(result, df)

    def test_missing_volume_is_not_a_traded_row(self):
        """§D.1 경계 사례: 거래량 결측 행은 `B`·`P` 후보가 아니다."""
        df = self._rows(before_volume=float("nan"))

        result = _adjust(df, _events((date(2018, 5, 2), 50.0)), date(2018, 5, 4))

        pd.testing.assert_frame_equal(result, df)


class TestAcAsf008IndependentGroups:
    """AC-ASF-008: 서로 다른 `B`의 이벤트는 따로 판정하고, 적용분은 누적곱한다."""

    def test_only_events_with_a_matching_step_accumulate(self):
        df = _frame(
            [
                (date(2024, 1, 2), 1000.0, 100),
                (date(2024, 2, 1), 500.0, 100),  # 1번(r=2): 단계 있음
                (date(2024, 3, 1), 505.0, 100),  # 2번(r=10): 단계 없음
                (date(2024, 4, 1), 505.0, 100),
                (date(2024, 4, 2), 505.0, 0),
                (date(2024, 4, 3), 101.0, 100),  # 3번(r=5): 자리표시 행 뒤 재개
                (date(2024, 4, 4), 100.0, 100),
            ]
        )
        events = _events(
            (date(2024, 2, 1), 2.0),
            (date(2024, 3, 1), 10.0),
            (date(2024, 4, 2), 5.0),
        )

        result = _adjust(df, events, date(2024, 4, 4))

        assert result["close_price"].tolist() == pytest.approx(
            [100.0, 100.0, 101.0, 101.0, 101.0, 101.0, 100.0]
        )
        assert result["volume"].tolist() == pytest.approx(
            [1000.0, 500.0, 500.0, 500.0, 0.0, 100.0, 100.0]
        )
