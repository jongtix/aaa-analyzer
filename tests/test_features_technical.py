"""src/analyzer/features/technical.py 기술적/가격-거래량 피처 테스트
(SPEC-ANALYZER-FEATURE-001 M2) + 가격 의존 피처 일괄 계산의 동등성
(SPEC-ANALYZER-INFER-003 M1, AC-AIV-001~005).

REQ-AF-021(KBAR)/REQ-AF-022(ROC/MA/STD/RANK)/REQ-AF-023(CORR)/REQ-AF-024
(관측치 부족 시 NaN 전파)을 검증한다(AC-AF-001~004).
"""

import math

import numpy as np
import pandas as pd
import pytest
from _pandas_helpers import col as column_of
from _price_feature_corpus import (
    CASES,
    EXACT_MATCH_COLUMNS,
    PRICE_FEATURE_COLUMNS,
    ROLLING_COLUMNS,
    Case,
    exact_grid_features,
    exact_rolling_features,
    frame_of,
    grid_of,
    legacy_grid_features,
    max_error_from_exact,
)

from analyzer.features.classification import FEATURE_REGISTRY, WINDOWS, FeatureClass
from analyzer.features.technical import (
    compute_price_dependent_features,
    compute_technical_features,
)


def _adjusted_price_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


class TestKbarRatios:
    """AC-AF-001 (REQ-AF-021): KBAR 비율 5종, open_price 정규화."""

    def test_kbar_ratios_match_worked_example(self):
        df = _adjusted_price_frame(
            [
                {
                    "trade_date": "2026-01-02",
                    "open_price": 10000.0,
                    "high_price": 10500.0,
                    "low_price": 9800.0,
                    "close_price": 10300.0,
                    "volume": 1000,
                }
            ]
        )

        result = compute_technical_features(df)
        row = result.iloc[0]

        assert row["KMID"] == pytest.approx(0.03, abs=1e-4)
        assert row["KLEN"] == pytest.approx(0.07, abs=1e-4)
        assert row["KUP"] == pytest.approx(0.02, abs=1e-4)
        assert row["KLOW"] == pytest.approx(0.02, abs=1e-4)
        assert row["KSFT"] == pytest.approx(0.03, abs=1e-4)

    def test_original_columns_preserved(self):
        df = _adjusted_price_frame(
            [
                {
                    "trade_date": "2026-01-02",
                    "open_price": 10000.0,
                    "high_price": 10500.0,
                    "low_price": 9800.0,
                    "close_price": 10300.0,
                    "volume": 1000,
                }
            ]
        )

        result = compute_technical_features(df)

        assert "trade_date" in result.columns
        assert result.loc[0, "trade_date"] == "2026-01-02"


class TestRollingRocMaStdRank:
    """AC-AF-002 (REQ-AF-022): ROC/MA/STD/RANK, w=5 worked example."""

    def _six_day_frame(self) -> pd.DataFrame:
        closes = [100, 105, 110, 115, 120, 125]
        return _adjusted_price_frame(
            [
                {
                    "trade_date": f"2026-01-0{i + 1}",
                    "open_price": c,
                    "high_price": c,
                    "low_price": c,
                    "close_price": c,
                    "volume": c * 10,
                }
                for i, c in enumerate(closes)
            ]
        )

    def test_roc_ma_std_rank_at_day6(self):
        df = self._six_day_frame()

        result = compute_technical_features(df)
        row = result.iloc[5]

        assert row["ROC_5"] == pytest.approx(0.25, abs=1e-4)
        assert row["MA_5"] == pytest.approx(-0.08, abs=1e-4)
        assert row["STD_5"] == pytest.approx(0.06325, abs=1e-3)
        assert row["RANK_5"] == pytest.approx(1.0, abs=1e-4)


class TestRollingCorr:
    """AC-AF-003 (REQ-AF-023): 가격-거래량 롤링 상관계수."""

    def test_corr_5_is_perfectly_correlated(self):
        closes = [100, 105, 110, 115, 120, 125]
        volumes = [1000, 1050, 1100, 1150, 1200, 1250]
        df = _adjusted_price_frame(
            [
                {
                    "trade_date": f"2026-01-0{i + 1}",
                    "open_price": c,
                    "high_price": c,
                    "low_price": c,
                    "close_price": c,
                    "volume": v,
                }
                for i, (c, v) in enumerate(zip(closes, volumes, strict=True))
            ]
        )

        result = compute_technical_features(df)

        assert result.iloc[5]["CORR_5"] == pytest.approx(1.0, abs=1e-4)


class TestRollingCorrTradingHaltZeroVariance:
    """AC-AF-003 (REQ-AF-023) 회귀 방어: 거래정지(volume=0) 구간이 롤링 윈도우에
    포함되면 종가·거래량 분산이 0에 수렴해 pandas가 0/0을 NaN 대신 inf/-inf로
    반환한다. supply_demand.py REQ-AF-032의 0-분모 방어(AC-AF-007)와 동일한
    패턴을 CORR_{window}에도 적용해야 한다.

    실측 재현(2026-08-16 SPEC-ANALYZER-TRAIN-OBSV-001 M7 라이브 검증 중 발견):
    035900 2007-07-16~2007-08-08(17거래일). 2007-07-27부터 거래정지(volume=0)가
    지속되며 종가도 정지 직전 값으로 고정된다. 2007-08-08 시점 CORR_10의 10일
    롤링 윈도우 안에서 종가·거래량 분산이 모두 0으로 수렴해 실제로
    CORR_10=-inf를 반환하던 캐시 피처 파일
    (features_domestic_2026-08-16_v1.parquet)에서 직접 확인한 결함.
    """

    def test_corr_10_is_nan_not_inf_when_trading_halt_enters_window(self):
        rows = [
            {
                "trade_date": "2007-07-16",
                "open_price": 591.954669978372,
                "high_price": 615.6328567775067,
                "low_price": 591.954669978372,
                "close_price": 591.954669978372,
                "volume": 481849.60000000003,
            },
            {
                "trade_date": "2007-07-18",
                "open_price": 615.6328567775067,
                "high_price": 615.6328567775067,
                "low_price": 568.2764831792371,
                "close_price": 591.954669978372,
                "volume": 817941.6000000001,
            },
            {
                "trade_date": "2007-07-19",
                "open_price": 591.954669978372,
                "high_price": 591.954669978372,
                "low_price": 544.5982963801022,
                "close_price": 568.2764831792371,
                "volume": 1273147.6,
            },
            {
                "trade_date": "2007-07-20",
                "open_price": 544.5982963801022,
                "high_price": 568.2764831792371,
                "low_price": 520.9201095809673,
                "close_price": 568.2764831792371,
                "volume": 1018242.0,
            },
            {
                "trade_date": "2007-07-23",
                "open_price": 544.5982963801022,
                "high_price": 615.6328567775067,
                "low_price": 520.9201095809673,
                "close_price": 544.5982963801022,
                "volume": 4418655.8,
            },
            {
                "trade_date": "2007-07-24",
                "open_price": 520.9201095809673,
                "high_price": 544.5982963801022,
                "low_price": 497.2419227818324,
                "close_price": 520.9201095809673,
                "volume": 1552396.8,
            },
            {
                "trade_date": "2007-07-25",
                "open_price": 520.9201095809673,
                "high_price": 520.9201095809673,
                "low_price": 473.5637359826975,
                "close_price": 497.2419227818324,
                "volume": 1210818.4000000001,
            },
            {
                "trade_date": "2007-07-26",
                "open_price": 497.2419227818324,
                "high_price": 497.2419227818324,
                "low_price": 426.20736238442777,
                "close_price": 426.20736238442777,
                "volume": 3167898.8000000003,
            },
            {
                "trade_date": "2007-07-27",
                "open_price": 426.20736238442777,
                "high_price": 426.20736238442777,
                "low_price": 426.20736238442777,
                "close_price": 426.20736238442777,
                "volume": 0.0,
            },
            {
                "trade_date": "2007-07-30",
                "open_price": 426.20736238442777,
                "high_price": 426.20736238442777,
                "low_price": 426.20736238442777,
                "close_price": 426.20736238442777,
                "volume": 0.0,
            },
            {
                "trade_date": "2007-07-31",
                "open_price": 426.20736238442777,
                "high_price": 426.20736238442777,
                "low_price": 426.20736238442777,
                "close_price": 426.20736238442777,
                "volume": 0.0,
            },
            {
                "trade_date": "2007-08-01",
                "open_price": 426.20736238442777,
                "high_price": 426.20736238442777,
                "low_price": 426.20736238442777,
                "close_price": 426.20736238442777,
                "volume": 0.0,
            },
            {
                "trade_date": "2007-08-02",
                "open_price": 426.20736238442777,
                "high_price": 426.20736238442777,
                "low_price": 426.20736238442777,
                "close_price": 426.20736238442777,
                "volume": 0.0,
            },
            {
                "trade_date": "2007-08-03",
                "open_price": 426.20736238442777,
                "high_price": 426.20736238442777,
                "low_price": 426.20736238442777,
                "close_price": 426.20736238442777,
                "volume": 0.0,
            },
            {
                "trade_date": "2007-08-06",
                "open_price": 426.20736238442777,
                "high_price": 426.20736238442777,
                "low_price": 426.20736238442777,
                "close_price": 426.20736238442777,
                "volume": 0.0,
            },
            {
                "trade_date": "2007-08-07",
                "open_price": 426.20736238442777,
                "high_price": 426.20736238442777,
                "low_price": 426.20736238442777,
                "close_price": 426.20736238442777,
                "volume": 0.0,
            },
            {
                "trade_date": "2007-08-08",
                "open_price": 426.20736238442777,
                "high_price": 426.20736238442777,
                "low_price": 426.20736238442777,
                "close_price": 426.20736238442777,
                "volume": 0.0,
            },
        ]
        df = _adjusted_price_frame(rows)

        result = compute_technical_features(df)
        corr_10 = result.iloc[-1]["CORR_10"]

        assert math.isnan(corr_10)
        assert not math.isinf(corr_10)


class TestNaNPropagationOnInsufficientObservations:
    """AC-AF-004 (REQ-AF-024): 관측치 부족 시 NaN, 0/전방채움 금지."""

    def test_all_rows_nan_when_history_shorter_than_window(self):
        closes = [100, 101, 102]
        df = _adjusted_price_frame(
            [
                {
                    "trade_date": f"2026-01-0{i + 1}",
                    "open_price": c,
                    "high_price": c,
                    "low_price": c,
                    "close_price": c,
                    "volume": c * 10,
                }
                for i, c in enumerate(closes)
            ]
        )

        result = compute_technical_features(df)

        for col in ("ROC_5", "MA_5", "STD_5", "RANK_5", "CORR_5"):
            assert bool(result[col].isna().all()), col


class TestAllTechnicalFeaturesClassifiable:
    """AC-AF-010 (REQ-AF-043): 산출 컬럼 전부가 분류 레지스트리에 등록되어야 한다."""

    def test_output_columns_subset_of_registry(self):
        from analyzer.features.classification import FEATURE_REGISTRY

        closes = [100 + i for i in range(6)]
        df = _adjusted_price_frame(
            [
                {
                    "trade_date": f"2026-01-0{i + 1}",
                    "open_price": c,
                    "high_price": c,
                    "low_price": c,
                    "close_price": c,
                    "volume": c * 10,
                }
                for i, c in enumerate(closes)
            ]
        )

        result = compute_technical_features(df)
        original_columns = set(df.columns)
        produced = set(result.columns) - original_columns

        assert produced, "no new columns produced"
        assert produced.issubset(FEATURE_REGISTRY.keys())
        assert len(produced) == 25


class TestWindowsSharedConstant:
    def test_uses_shared_windows_constant(self):
        assert WINDOWS == (5, 10, 20, 60)


class TestKbarZeroRangeEdgeCase:
    """spec.md §B edge case: high_price == low_price (무변동일)."""

    def test_high_equals_low_gives_zero_klen_and_equal_kup_klow(self):
        df = _adjusted_price_frame(
            [
                {
                    "trade_date": "2026-01-02",
                    "open_price": 10000.0,
                    "high_price": 10000.0,
                    "low_price": 10000.0,
                    "close_price": 10000.0,
                    "volume": 500,
                }
            ]
        )

        result = compute_technical_features(df)
        row = result.iloc[0]

        assert row["KLEN"] == pytest.approx(0.0, abs=1e-9)
        assert row["KUP"] == pytest.approx(row["KLOW"], abs=1e-9)
        assert not math.isnan(row["KUP"])


_CORPUS = pytest.mark.parametrize("case", CASES, ids=str)
_EXACT_TOLERANCE = 1e-12
_LEGACY_TOLERANCE = {"MA": 1e-12, "STD": 1e-7, "CORR": 1e-5}


def _values(features: pd.DataFrame, column: str) -> np.ndarray:
    return column_of(features, column).to_numpy(dtype=float)


class TestPriceDependentFeatureParity:
    """AC-AIV-001~003 (REQ-AIV-002): 일괄 계산은 학습 측 정의와 같은 값을 낸다.

    합격 기준은 spec.md §4다 — 기존 계산은 pandas rolling의 증분 잔차를 품으므로,
    MA/STD/CORR는 정확한 값(유리수 계산)과 비교하고 기존 계산과는 일반·짧은 이력에서만
    허용 오차로 비교한다. 나머지 묶음의 기존 대비 차이는 출력에 기록만 한다.
    """

    @_CORPUS
    def test_kbar_roc_rank_are_identical_to_legacy(self, case: Case):
        actual = compute_price_dependent_features(frame_of(case), grid_of(case))
        legacy = legacy_grid_features(case)

        for column in EXACT_MATCH_COLUMNS:
            # assert_array_equal은 NaN 위치와 무한대의 위치·부호까지 같아야 통과한다.
            np.testing.assert_array_equal(
                _values(actual, column), _values(legacy, column), err_msg=f"{case} {column}"
            )

    @_CORPUS
    def test_ma_std_corr_match_exact_values(self, case: Case):
        actual = compute_price_dependent_features(frame_of(case), grid_of(case))
        exact = exact_grid_features(case)

        errors = {c: max_error_from_exact(_values(actual, c), exact[c]) for c in ROLLING_COLUMNS}

        assert {c: e for c, e in errors.items() if e > _EXACT_TOLERANCE} == {}

    @_CORPUS
    def test_ma_std_corr_are_missing_only_where_undefined(self, case: Case):
        actual = compute_price_dependent_features(frame_of(case), grid_of(case))
        exact = exact_grid_features(case)

        for column in ROLLING_COLUMNS:
            values = _values(actual, column)
            undefined = np.array([value is None for value in exact[column]])
            np.testing.assert_array_equal(np.isnan(values), undefined, err_msg=f"{case} {column}")
            assert not np.isinf(values).any(), f"{case} {column}"

    @_CORPUS
    def test_ma_std_corr_difference_from_legacy(self, case: Case):
        actual = compute_price_dependent_features(frame_of(case), grid_of(case))
        legacy = legacy_grid_features(case)

        for stat, tolerance in _LEGACY_TOLERANCE.items():
            for window in WINDOWS:
                column = f"{stat}_{window}"
                new, old = _values(actual, column), _values(legacy, column)
                both = np.isfinite(new) & np.isfinite(old)
                difference = float(np.abs(new - old)[both].max(initial=0.0))
                missing_mismatch = int((np.isnan(new) != np.isnan(old)).sum())
                if case.compares_with_legacy:
                    assert missing_mismatch == 0, f"{case} {column}"
                    assert difference <= tolerance, f"{case} {column}"
                else:
                    print(
                        f"[기록] {case} {column} 기존 대비 최대 차이={difference:.3e} "
                        f"NaN 위치 차이={missing_mismatch}/{len(new)}"
                    )

    @pytest.mark.parametrize(("price", "step"), [(1_234_567.0, 1.0), (312.3456, 0.0001)])
    def test_nearly_constant_window_keeps_precision(self, price: float, step: float):
        # 가격 수준에 비해 변동이 아주 작은 창(말뭉치에 없는 경우) — 창 안의 값을 기준으로
        # 옮기지 않고 계산하면 CORR 오차가 1e-10대까지 커져 기준을 넘는다.
        rng = np.random.default_rng(0)
        for _ in range(20):
            closes = np.full(80, price)
            closes[rng.integers(25, 79)] += step
            frame = pd.DataFrame(
                {
                    "open_price": closes,
                    "high_price": closes,
                    "low_price": closes,
                    "close_price": closes,
                    "volume": rng.integers(10_000, 1_000_000, 80),
                }
            )
            prices = np.array([price])

            actual = compute_price_dependent_features(frame, prices)
            exact = exact_rolling_features(frame, prices)

            for column in ROLLING_COLUMNS:
                error = max_error_from_exact(_values(actual, column), exact[column])
                assert error <= _EXACT_TOLERANCE, column


class TestPriceDependentFeatureBatchIndependence:
    """AC-AIV-004 (REQ-AIV-003): 함께 계산한 가격의 개수·순서가 값에 영향을 주지 않는다."""

    @pytest.mark.parametrize("name", ["walk_50000", "halt_60_zero_ohl", "nan_close"])
    def test_batch_size_and_order_do_not_change_a_single_bit(self, name: str):
        # Arrange
        case = next(c for c in CASES if c.name == name)
        frame, grid = frame_of(case), grid_of(case)
        whole = compute_price_dependent_features(frame, grid)
        order = np.random.default_rng(7).permutation(len(grid))

        # Act
        shuffled = compute_price_dependent_features(frame, grid[order])
        singles = pd.concat(
            [compute_price_dependent_features(frame, grid[i : i + 1]) for i in range(len(grid))],
            ignore_index=True,
        )
        fives = pd.concat(
            [compute_price_dependent_features(frame, grid[i : i + 5]) for i in range(0, 121, 5)],
            ignore_index=True,
        )

        # Assert
        expected = whole.to_numpy()
        assert shuffled.to_numpy().tobytes() == expected[order].tobytes()
        assert singles.to_numpy().tobytes() == expected.tobytes()
        assert fives.to_numpy().tobytes() == expected.tobytes()


class TestPriceDependentFeatureColumns:
    """AC-AIV-005 (REQ-AIV-004): 두 계산의 열 집합은 항상 같다 — 학습 측에 열이 추가되면
    이 테스트가 실패해 일괄 계산도 함께 고치게 한다."""

    def test_columns_equal_training_side_and_registry(self):
        frame = frame_of(CASES[0])
        batch = compute_price_dependent_features(frame, grid_of(CASES[0])[:1])
        training = compute_technical_features(frame.tail(5))

        assert list(batch.columns) == [c for c in training.columns if c not in frame.columns]
        assert set(batch.columns) == {
            name for name, kind in FEATURE_REGISTRY.items() if kind is FeatureClass.PRICE_DERIVED
        }
        assert set(batch.columns) == set(PRICE_FEATURE_COLUMNS)
