"""완료된 스윕 건너뛰기와 점 신호·격자 중앙 등급 비교 테스트
(SPEC-ANALYZER-INFER-003 M2, AC-AIV-011~016).

파이프라인·스윕·저장 SQL은 실제 코드를 그대로 실행하고, 시세 조회와 모델 예측만
대역으로 바꾼다. 저장소는 SQLite 파일이다 — `engine.dispose()` 뒤에도 남아 있어 같은
거래일을 다시 실행하는 상황을 재현한다. 테이블은 collector V43/V44/V50의 컬럼과
UNIQUE 키를 옮겼다.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine

from analyzer.data.models import TradingCalendar
from analyzer.inference import pipeline as pipeline_module
from analyzer.inference import sweep as sweep_module
from analyzer.inference.metrics import InferenceMetrics
from analyzer.inference.outcome import InferenceOutcome, resolve_exit_code
from analyzer.inference.resolution import ServingPlan, SkipReason

_SCHEMA = (
    """CREATE TABLE trading_signals (
        id INTEGER PRIMARY KEY, stock_id, trade_date, horizon, score, p10, p90, lgbm_score,
        xgb_score, signal_class, confidence, regime_suppressed, model_version, created_at,
        updated_at, UNIQUE (stock_id, trade_date, horizon))""",
    """CREATE TABLE signal_price_bands (
        id INTEGER PRIMARY KEY, stock_id, trade_date, horizon, boundary_set, band_seq,
        price_low, price_high, signal_class, regime_suppressed, model_version, created_at,
        UNIQUE (stock_id, trade_date, horizon, boundary_set, band_seq))""",
    """CREATE TABLE signal_price_curves (
        id INTEGER PRIMARY KEY, stock_id, trade_date, horizon, prev_close, grid_step_pct,
        curve, model_version, created_at, UNIQUE (stock_id, trade_date, horizon))""",
)

_DATES = [
    day for day in (date(2026, 1, 1) + timedelta(days=i) for i in range(91)) if day.weekday() < 5
]
_TRADE_DATE = _DATES[-1]
_MATCHING_SCORE = 0.08
"""격자 중앙과 점 신호가 함께 쓰는 기본 score. 국내 D20 경계(BUY 시작점)는 DEMOTE 0.0648,
BASE 0.0749, PROMOTE 0.0849라서 세 세트의 등급이 BUY·BUY·HOLD로 갈린다."""


def _create_store(path: Path) -> Engine:
    engine = create_engine(f"sqlite:///{path}")

    @event.listens_for(engine, "before_cursor_execute", retval=True)
    def _bind_dates_as_text(_conn, _cursor, statement, parameters, _context, _many):  # noqa: ANN001
        # sqlite3의 기본 날짜 어댑터는 폐기 예정이라 문자열로 바꿔 넘긴다.
        bound = tuple(v.isoformat() if isinstance(v, date) else v for v in parameters)
        return statement, bound

    return engine


def _flat_ohlcv(stock_code: str, days: int) -> pd.DataFrame:
    """종가가 1,000원으로 일정한 이력 — 격자 중앙의 `ROC_60`이 정확히 0이 된다."""
    dates = _DATES[-days:]
    return pd.DataFrame(
        {
            "stock_code": stock_code,
            "trade_date": dates,
            "open_price": 1000.0,
            "high_price": 1010.0,
            "low_price": 990.0,
            "close_price": 1000.0,
            "volume": [1000 + i for i in range(len(dates))],
        }
    )


def _curve_through(center: float) -> Callable[[np.ndarray], np.ndarray]:
    """격자 중앙(ROC=0)에서 `center`를 지나고 가격이 오르면 커지는 score 곡선."""
    return lambda roc: center + roc


@dataclass
class _Cycle:
    """국내 추론 사이클 실행기와 외부 의존성 대역."""

    engine: Engine
    models_root: Path
    stocks: list[str] = field(default_factory=lambda: ["AAA"])
    horizons: tuple[int, ...] = (20, 60)
    trained_date: date = date(2026, 8, 1)
    point_scores: dict[str, float] = field(default_factory=dict)
    score_curve: Callable[[np.ndarray], np.ndarray] = field(
        default_factory=lambda: _curve_through(_MATCHING_SCORE)
    )
    history_days: dict[str, int] = field(default_factory=dict)
    broken_history: set[str] = field(default_factory=set)
    point_skips: set[str] = field(default_factory=set)
    metrics: MagicMock = field(default_factory=lambda: MagicMock(spec=InferenceMetrics))
    publish: MagicMock = field(default_factory=MagicMock)
    insert_signal: MagicMock = field(default_factory=MagicMock)
    prepare: MagicMock = field(default_factory=MagicMock)
    compute_prices: MagicMock = field(default_factory=MagicMock)

    def run(self) -> InferenceOutcome:
        for spy in (
            self.metrics,
            self.publish,
            self.insert_signal,
            self.prepare,
            self.compute_prices,
        ):
            spy.reset_mock()
        return pipeline_module.run_market_inference(
            "domestic", trace_id="t", models_root=self.models_root, trade_date=_TRADE_DATE
        )

    def rows(self, table: str, where: str = "1 = 1") -> list[tuple]:
        with self.engine.connect() as conn:
            return [
                tuple(row)
                for row in conn.execute(text(f"SELECT * FROM {table} WHERE {where} ORDER BY id"))
            ]

    def delete(self, table: str, where: str) -> None:
        with self.engine.begin() as conn:
            assert conn.execute(text(f"DELETE FROM {table} WHERE {where}")).rowcount > 0

    # --- 파이프라인·스윕이 부르는 외부 의존성 대역 ---

    def universe(self, *_args) -> pd.DataFrame:
        return pd.DataFrame(
            [(i, code, "A", None) for i, code in enumerate(self.stocks, start=1)],
            columns=["stock_id", "stock_code", "grade", "delisted_at"],
        )

    def serving_plan(self, _root: Path, market: str, horizon: int) -> ServingPlan | SkipReason:
        if horizon not in self.horizons:
            return SkipReason.NO_MANIFEST
        manifest = MagicMock()
        manifest.trained_date = self.trained_date
        return ServingPlan(
            market=market,
            horizon=horizon,
            active_strategy="xgboost",
            algorithms=("xgboost",),
            manifests={"xgboost": manifest},
            model_paths={"xgboost": self.models_root / "model.ubj"},
        )

    def point_features(self, _engine, _calendar, stock_codes, _as_of, **_kwargs):  # noqa: ANN001
        return {
            code: SkipReason.FEATURE_INSUFFICIENT
            if code in self.point_skips
            else pd.DataFrame({"stock_code": [code]})
            for code in stock_codes
        }

    def point_prediction(self, _plan: ServingPlan, features: pd.DataFrame) -> dict[str, float]:
        return {"xgboost": self.point_scores.get(features["stock_code"].iloc[0], _MATCHING_SCORE)}

    def grid_prediction(self, _plan: ServingPlan, matrix: pd.DataFrame) -> dict[str, np.ndarray]:
        return {"xgboost": self.score_curve(matrix["ROC_60"].to_numpy(dtype=float))}

    def ohlcv(self, _engine, stock_code: str, **_kwargs) -> pd.DataFrame:  # noqa: ANN001
        if stock_code in self.broken_history:
            raise RuntimeError("시세 조회 실패(시뮬레이션)")
        return _flat_ohlcv(stock_code, self.history_days.get(stock_code, len(_DATES)))


@pytest.fixture
def cycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Cycle:
    engine = _create_store(tmp_path / "store.db")
    with engine.begin() as conn:
        for ddl in _SCHEMA:
            conn.execute(text(ddl))

    cycle = _Cycle(engine=engine, models_root=tmp_path)
    calendar = TradingCalendar(calendar_code="KRX", trading_days=frozenset(_DATES))
    cycle.insert_signal = MagicMock(wraps=pipeline_module.insert_trading_signal)
    cycle.prepare = MagicMock(wraps=sweep_module.prepare_sweep_context)
    cycle.compute_prices = MagicMock(wraps=sweep_module.compute_price_dependent_features)

    for name, replacement in {
        "build_engine": lambda *_a: engine,
        "get_db_config": MagicMock(),
        "get_inference_config": MagicMock(),
        "build_redis_client": MagicMock(),
        "InferenceMetrics": lambda: cycle.metrics,
        "fetch_market_calendar": lambda *_a: calendar,
        "fetch_stock_universe": cycle.universe,
        "resolve_serving_targets": cycle.serving_plan,
        "resolve_latest_quantile_manifest": MagicMock(),
        "assemble_inference_features_batch": cycle.point_features,
        "predict_point_models": cycle.point_prediction,
        "predict_quantile_models": lambda *_a: (-0.1, 0.2),
        "insert_trading_signal": cycle.insert_signal,
        "publish_trading_signal": cycle.publish,
    }.items():
        monkeypatch.setattr(pipeline_module, name, replacement)
    for name, replacement in {
        "resolve_feature_columns": lambda _path: ["ROC_60"],
        "fetch_daily_ohlcv": cycle.ohlcv,
        "fetch_corporate_events": lambda *_a: pd.DataFrame(
            columns=[
                "event_type",
                "event_date",
                "stock_rate",
                "cash_amount",
                "event_subtype",
                "ex_dividend_date",
                "currency_code",
            ]
        ),
        "predict_point_models_batch": cycle.grid_prediction,
        "detect_manifest_race": lambda *_a: False,
        "prepare_sweep_context": cycle.prepare,
        "compute_price_dependent_features": cycle.compute_prices,
    }.items():
        monkeypatch.setattr(sweep_module, name, replacement)
    # `get_logger()`가 전파를 꺼 두므로 caplog가 받도록 이 테스트에서만 켠다.
    for module in (pipeline_module, sweep_module):
        monkeypatch.setattr(module.logger, "propagate", True)
    return cycle


def _cycle_summary(caplog: pytest.LogCaptureFixture) -> dict[str, int]:
    """사이클 종료 로그가 정확히 한 줄인지 확인하고 집계 숫자를 읽는다."""
    lines = [r.getMessage() for r in caplog.records if "추론 사이클 종료" in r.getMessage()]
    assert len(lines) == 1, lines
    return {key: int(value) for key, value in re.findall(r"(sweep_\w+|grade_\w+)=(\d+)", lines[0])}


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


_TABLES = ("trading_signals", "signal_price_bands", "signal_price_curves")


class TestCompletedSweepIsSkipped:
    def test_rerun_does_not_prepare_or_compute_and_keeps_rows(self, cycle: _Cycle):
        """AC-AIV-011"""
        cycle.stocks = ["AAA", "BBB"]
        cycle.run()
        assert cycle.prepare.call_count == 4  # 종목 2 × horizon 2
        stored = {table: cycle.rows(table) for table in _TABLES}
        assert len(stored["signal_price_curves"]) == 4

        cycle.run()

        cycle.prepare.assert_not_called()
        cycle.compute_prices.assert_not_called()
        assert {table: cycle.rows(table) for table in _TABLES} == stored

    def test_other_trade_date_or_stock_rows_do_not_count_as_complete(self, cycle: _Cycle):
        """AC-AIV-011: 완료는 (종목, 거래일, horizon)이 모두 같은 행으로만 판정한다."""
        cycle.horizons = (20,)
        cycle.run()
        with cycle.engine.begin() as conn:
            for table in ("signal_price_bands", "signal_price_curves"):
                conn.execute(text(f"UPDATE {table} SET trade_date = '2026-03-02'"))
        cycle.run()
        assert cycle.prepare.call_count == 1

        cycle.horizons = (60,)
        cycle.run()
        assert cycle.prepare.call_count == 1

        cycle.stocks = ["AAA", "BBB"]
        cycle.run()
        assert [call.args[2] for call in cycle.prepare.call_args_list] == ["BBB"]


class TestPartialResultsAreFilled:
    @pytest.mark.parametrize(
        ("table", "where"),
        [
            ("signal_price_bands", "horizon = 'D20' AND boundary_set = 'PROMOTE'"),
            ("signal_price_bands", "horizon = 'D20' AND boundary_set = 'DEMOTE'"),
            ("signal_price_curves", "horizon = 'D20'"),
        ],
        ids=["promote_missing", "demote_missing", "curve_missing"],
    )
    def test_only_missing_result_is_stored(self, cycle: _Cycle, table: str, where: str):
        """AC-AIV-012: 두 번째 실행은 모델과 score를 바꿔, 남아 있던 행이 새 결과로
        바뀌면 드러나게 한다."""
        cycle.run()
        cycle.delete(table, where)
        remaining = {name: cycle.rows(name) for name in _TABLES}
        assert cycle.rows(table, where) == []

        cycle.trained_date = date(2026, 8, 15)
        cycle.score_curve = _curve_through(0.05)
        cycle.run()

        assert cycle.prepare.call_count == 1
        filled = cycle.rows(table, where)
        assert filled
        assert all("domestic_20_xgboost_2026-08-15" in row for row in filled)
        for name in _TABLES:
            added = filled if name == table else []
            assert sorted(cycle.rows(name)) == sorted(remaining[name] + added)


class TestSignalPathIsPreserved:
    def test_rerun_repeats_insert_attempt_publish_and_metric(self, cycle: _Cycle):
        """AC-AIV-013"""
        cycle.stocks = ["AAA", "BBB"]
        cycle.run()
        first_published = list(cycle.publish.call_args_list)
        first_recorded = list(cycle.metrics.record_signal.call_args_list)
        assert cycle.insert_signal.call_count == len(first_published) == len(first_recorded) == 4

        cycle.run()

        cycle.prepare.assert_not_called()
        assert cycle.insert_signal.call_count == 4
        assert [c.kwargs for c in cycle.publish.call_args_list] == [
            c.kwargs for c in first_published
        ]
        assert list(cycle.metrics.record_signal.call_args_list) == first_recorded

    def test_rerun_is_neither_skip_nor_partial_failure(self, cycle: _Cycle):
        """AC-AIV-014"""
        cycle.stocks = ["AAA", "BBB"]
        first = cycle.run()

        outcome = cycle.run()

        cycle.prepare.assert_not_called()
        assert outcome == first
        assert outcome.partial_failures == 0
        assert resolve_exit_code(outcome) == 0
        cycle.metrics.record_skip.assert_not_called()


class TestCycleLog:
    def test_counts_match_mixed_cycle(self, cycle: _Cycle, caplog: pytest.LogCaptureFixture):
        """AC-AIV-015: 스킵되거나 오류로 끝난 스윕도 수행으로, 점 신호 단계에서 멈춘
        종목은 어느 쪽에도 세지 않는다."""
        cycle.horizons = (20,)
        cycle.run()  # AAA만 완료
        cycle.stocks = ["AAA", "NEW", "SHORT", "BROKEN", "NOSIGNAL"]
        cycle.history_days = {"SHORT": 30}
        cycle.broken_history = {"BROKEN"}
        cycle.point_skips = {"NOSIGNAL"}

        with caplog.at_level(logging.INFO):
            caplog.clear()
            cycle.run()

        assert [call.args[2] for call in cycle.prepare.call_args_list] == ["NEW", "SHORT", "BROKEN"]
        assert _cycle_summary(caplog) == {
            "sweep_performed": 3,
            "sweep_skipped_complete": 1,
            "grade_mismatch": 0,
        }

    def test_failed_completion_lookup_fails_only_that_stock(
        self, cycle: _Cycle, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ):
        """plan.md PD-3: 판정 조회 실패는 삼키지 않고 종목 단위 예외 경계가 처리한다.
        스윕을 시작하지 않았으므로 어느 쪽에도 세지 않는다."""
        cycle.horizons = (20,)
        cycle.stocks = ["AAA", "BBB"]
        original = pipeline_module.is_sweep_complete

        def _fail_for_first_stock(engine: Engine, **kwargs) -> bool:
            if kwargs["stock_id"] == 1:
                raise RuntimeError("DB 조회 실패(시뮬레이션)")
            return original(engine, **kwargs)

        monkeypatch.setattr(pipeline_module, "is_sweep_complete", _fail_for_first_stock)

        with caplog.at_level(logging.INFO):
            outcome = cycle.run()

        assert [call.args[2] for call in cycle.prepare.call_args_list] == ["BBB"]
        assert outcome.partial_failures == 1
        assert cycle.metrics.record_skip.call_args_list[0].kwargs["reason"] == (
            SkipReason.UNEXPECTED_ERROR
        )
        assert _cycle_summary(caplog)["sweep_performed"] == 1
        assert _cycle_summary(caplog)["sweep_skipped_complete"] == 0


class TestPointSignalMatchesGridCenter:
    def test_mismatch_warns_once_and_does_not_block_storage(
        self, cycle: _Cycle, caplog: pytest.LogCaptureFixture
    ):
        """AC-AIV-016: 여러 경계 세트에서 갈려도 종목·horizon당 WARN은 한 번이다."""
        cycle.horizons = (20,)
        cycle.stocks = ["DIFF", "SAME"]
        cycle.point_scores = {"DIFF": 0.01}

        with caplog.at_level(logging.INFO):
            outcome = cycle.run()

        (warning,) = _warnings(caplog)
        for expected in ("stock=DIFF", "horizon=20", "0.01", "0.08", "HOLD", "BUY"):
            assert expected in warning
        assert "BASE" in warning and "DEMOTE" in warning and "PROMOTE" not in warning
        assert _cycle_summary(caplog)["grade_mismatch"] == 1
        assert len(cycle.rows("signal_price_curves")) == 2
        with cycle.engine.connect() as conn:
            sets = conn.execute(
                text("SELECT DISTINCT stock_id, boundary_set FROM signal_price_bands")
            ).all()
        assert len(sets) == 4
        assert resolve_exit_code(outcome) == 0
        # D60은 서빙 대상이 없어 원래 스킵되는 조합이다. 등급 불일치로 늘어난 스킵은 없다.
        assert [c.kwargs["reason"] for c in cycle.metrics.record_skip.call_args_list] == [
            SkipReason.NO_MANIFEST
        ]

    @pytest.mark.parametrize(
        ("center", "point", "boundary_set"),
        [(0.08, 0.07, "BASE"), (0.08, 0.09, "PROMOTE"), (0.07, 0.06, "DEMOTE")],
    )
    def test_single_boundary_set_mismatch_warns(
        self,
        cycle: _Cycle,
        caplog: pytest.LogCaptureFixture,
        center: float,
        point: float,
        boundary_set: str,
    ):
        """AC-AIV-016: 경계 세트 하나에서만 갈려도 WARN이 남는다."""
        cycle.horizons = (20,)
        cycle.score_curve = _curve_through(center)
        cycle.point_scores = {"AAA": point}

        with caplog.at_level(logging.INFO):
            cycle.run()

        (warning,) = _warnings(caplog)
        assert re.findall("BASE|PROMOTE|DEMOTE", warning) == [boundary_set]
        assert _cycle_summary(caplog)["grade_mismatch"] == 1

    def test_comparison_uses_grades_before_band_merge(
        self, cycle: _Cycle, caplog: pytest.LogCaptureFixture
    ):
        """REQ-AIV-013: 중앙 한 점만 BUY인 곡선은 병합 뒤 HOLD 밴드에 흡수되지만, 병합 전
        등급은 점 신호와 같으므로 불일치가 아니다."""
        cycle.horizons = (20,)
        cycle.score_curve = lambda roc: np.where(np.abs(roc) < 1e-9, 0.15, 0.0)
        cycle.point_scores = {"AAA": 0.15}

        with caplog.at_level(logging.INFO):
            cycle.run()

        with cycle.engine.connect() as conn:
            merged = conn.execute(text("SELECT DISTINCT signal_class FROM signal_price_bands"))
            assert merged.scalars().all() == ["HOLD"]
        assert _warnings(caplog) == []
        assert _cycle_summary(caplog)["grade_mismatch"] == 0

    def test_mismatch_is_reported_even_when_result_is_discarded(
        self, cycle: _Cycle, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ):
        """REQ-AIV-013: 비교 조건은 "격자를 평가했을 때"다. 학습 잡 레이스로 결과를
        버리는 스윕도 비교 결과는 남긴다."""
        cycle.horizons = (20,)
        cycle.point_scores = {"AAA": 0.01}
        monkeypatch.setattr(sweep_module, "detect_manifest_race", lambda *_a: True)

        with caplog.at_level(logging.INFO):
            cycle.run()

        assert len(_warnings(caplog)) == 1
        assert _cycle_summary(caplog)["grade_mismatch"] == 1
        assert cycle.rows("signal_price_bands") == []

    def test_skipped_sweep_is_not_compared(self, cycle: _Cycle, caplog: pytest.LogCaptureFixture):
        """plan.md PD-5: 건너뛴 스윕은 격자 점수가 없으므로 비교하지 않는다."""
        cycle.horizons = (20,)
        cycle.run()
        cycle.point_scores = {"AAA": 0.01}

        with caplog.at_level(logging.INFO):
            caplog.clear()
            cycle.run()

        cycle.prepare.assert_not_called()
        assert _warnings(caplog) == []
        assert _cycle_summary(caplog)["grade_mismatch"] == 0
