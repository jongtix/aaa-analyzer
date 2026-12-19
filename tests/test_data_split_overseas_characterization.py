"""해외 SPLIT 조정의 현재 출력 고정 — 특성 테스트 (SPEC-ANALYZER-SPLITFIX-001 M1, AC-ASF-009).

REQ-ASF-010: 해외 캘린더 입력은 `trade_date < event_date` 조정을 그대로 유지한다.
국내 판정 규칙이 해외 경로로 새지 않는지 확인하기 위해, 국내였다면 다른 결과가
나올 모양의 입력(자리표시 행, 가격 단계 없음, 이벤트 이후 행 없음)을 고정한다.
기대값은 현재 공식(`price / stock_rate`, `volume * stock_rate`)으로 계산한 값이다.
"""

from datetime import date

import pandas as pd

from analyzer.data.adjustment import HANDLER_REGISTRY, adjust_prices
from analyzer.data.models import TradingCalendar
from analyzer.data.split import adjust_split


def _overseas_calendar() -> TradingCalendar:
    return TradingCalendar(calendar_code="NYSE", trading_days=frozenset())


def _frame(rows: list[tuple[date, float, int]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trade_date": [row[0] for row in rows],
            "close_price": [row[1] for row in rows],
            "volume": [row[2] for row in rows],
        }
    )


def _split_event(event_date: date, stock_rate: float) -> pd.DataFrame:
    return pd.DataFrame(
        {"event_type": ["SPLIT"], "event_date": [event_date], "stock_rate": [stock_rate]}
    )


class TestOverseasOutputUnchanged:
    def test_split_handler_is_the_one_under_test(self):
        assert HANDLER_REGISTRY["SPLIT"] is adjust_split

    def test_placeholder_rows_after_event_date_stay_unadjusted(self):
        """(가) 자리표시 행이 있어도 경계는 `event_date`다."""
        df = _frame(
            [
                (date(2018, 4, 26), 2_600_000.0, 1000),
                (date(2018, 4, 27), 2_650_000.0, 1000),
                (date(2018, 5, 2), 2_650_000.0, 0),
                (date(2018, 5, 3), 2_650_000.0, 0),
                (date(2018, 5, 4), 53_000.0, 50_000),
            ]
        )

        result = adjust_prices(
            df,
            _split_event(date(2018, 5, 2), 50.0),
            as_of_date=date(2018, 5, 4),
            calendar=_overseas_calendar(),
        )

        expected = _frame(
            [
                (date(2018, 4, 26), 52_000.0, 50_000),
                (date(2018, 4, 27), 53_000.0, 50_000),
                (date(2018, 5, 2), 2_650_000.0, 0),
                (date(2018, 5, 3), 2_650_000.0, 0),
                (date(2018, 5, 4), 53_000.0, 50_000),
            ]
        )
        pd.testing.assert_frame_equal(result, expected, check_dtype=False)

    def test_event_without_price_step_is_still_applied(self):
        """(나) 가격 단계가 없어도 해외는 그대로 조정한다."""
        df = _frame(
            [
                (date(2000, 4, 19), 290_000.0, 100),
                (date(2000, 4, 20), 294_000.0, 100),
                (date(2000, 4, 21), 302_000.0, 100),
                (date(2000, 4, 24), 305_000.0, 100),
            ]
        )

        result = adjust_prices(
            df,
            _split_event(date(2000, 4, 21), 10.0),
            as_of_date=date(2000, 4, 24),
            calendar=_overseas_calendar(),
        )

        expected = _frame(
            [
                (date(2000, 4, 19), 29_000.0, 1000),
                (date(2000, 4, 20), 29_400.0, 1000),
                (date(2000, 4, 21), 302_000.0, 100),
                (date(2000, 4, 24), 305_000.0, 100),
            ]
        )
        pd.testing.assert_frame_equal(result, expected, check_dtype=False)

    def test_event_without_rows_after_it_is_still_applied(self):
        """(다) 이벤트 이후 행이 없어도 적용한다(AC-AD-002·005b·009 픽스처 모양)."""
        df = _frame([(date(2024, 5, 1), 100.0, 10)])

        result = adjust_prices(
            df,
            _split_event(date(2024, 6, 1), 2.0),
            as_of_date=date(2024, 6, 1),
            calendar=_overseas_calendar(),
        )

        expected = _frame([(date(2024, 5, 1), 50.0, 20)])
        pd.testing.assert_frame_equal(result, expected, check_dtype=False)
