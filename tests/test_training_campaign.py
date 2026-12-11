"""src/analyzer/training/campaign.py 캠페인 오케스트레이션 골격 테스트.

SPEC-ANALYZER-TRAIN-EVAL-001 M3. 합성 축소 데이터만 사용한다 —
실 DB 접속·라이브 캠페인 실행은 수행하지 않는다(F15, plan.md §F M3
순서 의존성 경고). 검증 대상:
1. 시장당 데이터셋 조립 호출 횟수 정확히 1회(REQ-ATE-022, 모킹).
2. 1회 튜닝이 초기 학습 이력 구간만 사용(평가 구간 데이터 미노출, REQ-ATE-027).
3. 동결 하이퍼파라미터가 모든 폴드 학습 호출에 동일하게 전달(REQ-ATE-028).
4. `purged_walk_forward_split()`가 실제로 호출됨(REQ-ATE-027, 모킹 확인).
"""

import json
from datetime import date
from pathlib import Path
from typing import cast
from unittest.mock import MagicMock, patch

import numpy as np
import optuna
import pandas as pd
import pytest
from _pandas_helpers import col

from analyzer.training import campaign as campaign_module
from analyzer.training.backtest import BacktestMetrics
from analyzer.training.campaign import (
    CAMPAIGN_OOS_EVALUATION_SPAN_YEARS,
    CAMPAIGN_OPTUNA_TRIALS,
    CAMPAIGN_TIMEOUT_HOURS,
    CAMPAIGN_VAL_SIZE_TRADING_DAYS,
    POINT_ALGORITHMS,
    POINT_COMBOS,
    MarketHorizonFoldRecord,
    _initial_train_end_index,
    main,
    resolve_tuning_split,
    run_campaign_for_market_horizon,
    run_walk_forward_campaign,
    run_walk_forward_campaign_and_activate,
)
from analyzer.training.models import HORIZONS, MARKETS


def _crafted_fold_records(
    n_folds: int,
    lgbm_mean: float = 0.20,
    xgb_mean: float = -0.10,
    jitter: float = 0.01,
) -> list[MarketHorizonFoldRecord]:
    """GATE-1/2/3(12/전체/52주 롤링)를 통과시키는 lgbm 안정 시계열 +
    GATE-2에서 탈락하는 xgb 시계열을 합성한다 — 52개 이상의 폴드로
    `activate_market_horizon_combo()`의 실제 배포 분기(711~778줄)를
    실행시키기 위한 헬퍼(GATE-3 CAMPAIGN_GATE3_ROLLING_WEEKS=52 충족)."""
    base = pd.Timestamp("2020-01-06")
    records: list[MarketHorizonFoldRecord] = []
    for i in range(n_folds):
        sign = 1.0 if i % 2 == 0 else -1.0
        lgbm_ic = lgbm_mean + sign * jitter
        xgb_ic = xgb_mean + sign * jitter
        ens_ic = (lgbm_ic + xgb_ic) / 2
        records.append(
            MarketHorizonFoldRecord(
                fold_index=i,
                train_end=cast(pd.Timestamp, base + pd.Timedelta(weeks=i)),
                val_start=cast(pd.Timestamp, base + pd.Timedelta(weeks=i, days=1)),
                val_end=cast(pd.Timestamp, base + pd.Timedelta(weeks=i, days=6)),
                lightgbm_metrics=BacktestMetrics(
                    hit_rate=0.55,
                    pearson_ic=lgbm_ic,
                    rank_ic=lgbm_ic,
                    precision=0.5,
                    sharpe_ratio=0.1,
                    max_drawdown=-0.05,
                    confidence_calibration=0.5,
                ),
                xgboost_metrics=BacktestMetrics(
                    hit_rate=0.50,
                    pearson_ic=xgb_ic,
                    rank_ic=xgb_ic,
                    precision=0.5,
                    sharpe_ratio=0.0,
                    max_drawdown=-0.05,
                    confidence_calibration=0.5,
                ),
                ensemble_metrics=BacktestMetrics(
                    hit_rate=0.52,
                    pearson_ic=ens_ic,
                    rank_ic=ens_ic,
                    precision=0.5,
                    sharpe_ratio=0.05,
                    max_drawdown=-0.05,
                    confidence_calibration=0.5,
                ),
            )
        )
    return records


def _make_synthetic_panel(n_dates: int, n_stocks: int = 1, seed: int = 42) -> pd.DataFrame:
    """합성 단일/다종목 패널 — `KMID` 피처 1개 + `label_D20`/`label_D60` 레이블."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2016-01-04", periods=n_dates)

    frames = []
    for stock_index in range(n_stocks):
        stock_code = f"S{stock_index}"
        frames.append(
            pd.DataFrame(
                {
                    "stock_code": stock_code,
                    "trade_date": dates,
                    "KMID": rng.normal(size=n_dates),
                    "label_D20": rng.normal(scale=0.02, size=n_dates),
                    "label_D60": rng.normal(scale=0.03, size=n_dates),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def _make_panel_with_label_lookahead_tail(
    n_dates: int, n_stocks: int = 2, seed: int = 7
) -> pd.DataFrame:
    """실제 레이블 계산과 동일한 **꼬리 결측**을 재현한 합성 패널.

    `label_D{h}`는 그 행의 `trade_date` 이후 h영업일치 미래 가격이 있어야
    계산된다(REQ-AL-030) — 데이터 축의 마지막 h거래일은 아직 미래
    데이터가 없어 구조적으로 `label_D{h}`가 NaN
    (`exclude_reason="insufficient_future_data"`)이다. `_make_synthetic_panel()`은
    전 구간에 레이블을 채워 이 꼬리 사각지대를 모델링하지 않으므로,
    폴드 산식이 그 구간을 침범해도 테스트가 잡아내지 못한다.
    """
    panel = _make_synthetic_panel(n_dates=n_dates, n_stocks=n_stocks, seed=seed)
    dates = pd.DatetimeIndex(sorted(panel["trade_date"].unique()))
    for horizon in HORIZONS:
        tail_start = dates[len(dates) - horizon]
        panel.loc[panel["trade_date"] >= tail_start, f"label_D{horizon}"] = np.nan
    return panel


class TestEvaluationFoldCountRespectsLabelLookaheadTail:
    """회귀: `_resolve_evaluation_fold_count()`가 purge gap만 차감하고 레이블
    전방 관측(lookahead) 꼬리를 차감하지 않아, 마지막 폴드의 검증 윈도우가
    `label_D60`이 구조적으로 존재하지 않는 구간(축 마지막 60거래일)에
    들어가 검증 표본이 0개가 되던 결함.

    `PURGE_GAP_TRADING_DAYS[60] == 60`이 `max(HORIZONS) == 60`과 우연히
    같은 값이라 gap 1회 차감으로 충분해 보이지만, 둘은 서로 다른 개념이며
    각각 독립적으로 예약돼야 한다.

    라이브 캠페인에서는 `domestic horizon=60` 조합의 마지막 폴드가
    `LGBMRegressor.predict()`에 0행 배열을 넘겨 `ValueError`를 냈고,
    조합 단위 try/except(AC-ATE-008) 때문에 그 조합의 폴드 기록 전체가
    유실됐다.
    """

    N_DATES = 350
    INITIAL_TRAIN_END_IDX = 200
    VAL_SIZE = 5

    def _n_folds(self) -> int:
        return campaign_module._resolve_evaluation_fold_count(
            self.N_DATES, self.INITIAL_TRAIN_END_IDX, self.VAL_SIZE
        )

    def test_every_fold_val_window_has_computable_labels_for_every_horizon(self):
        panel = _make_panel_with_label_lookahead_tail(self.N_DATES)
        trade_dates = campaign_module.extract_global_trade_date_axis(panel)
        sorted_panel, sorted_dates = campaign_module.build_date_sorted_panel(panel)
        n_folds = self._n_folds()
        assert n_folds >= 1

        # REQ-ATE-015: 동일 시장의 D20/D60은 같은 n_folds(=같은 train_end
        # 시퀀스)를 공유하므로, 그 공유 값이 **모든** horizon에서 안전해야 한다.
        for horizon in HORIZONS:
            index_bounds_list = campaign_module.weekly_stride_fold_index_bounds(
                n_dates=len(trade_dates),
                horizon=horizon,
                initial_train_end=self.INITIAL_TRAIN_END_IDX,
                val_size=self.VAL_SIZE,
                n_folds=n_folds,
            )
            for fold_index, index_bounds in enumerate(index_bounds_list):
                date_bounds = campaign_module.map_index_bounds_to_dates(index_bounds, trade_dates)
                _, val_df = campaign_module.slice_sorted_panel_by_date_bounds(
                    sorted_panel, sorted_dates, date_bounds
                )
                _, _, y_val = campaign_module.train_module._split_features_and_labels(
                    val_df, horizon
                )
                assert len(y_val) > 0, (
                    f"horizon={horizon} fold={fold_index}의 검증 표본이 0개다 "
                    f"(bounds={index_bounds}) — 레이블 전방 관측 꼬리 침범"
                )

    def test_max_horizon_campaign_completes_every_fold(self):
        """마지막 폴드에서 `predict()`가 0행 배열을 받아 터지던 경로 자체를 재현한다."""
        panel = _make_panel_with_label_lookahead_tail(self.N_DATES)
        n_folds = self._n_folds()

        records = run_campaign_for_market_horizon(
            panel,
            market="domestic",
            horizon=max(HORIZONS),
            initial_train_end_idx=self.INITIAL_TRAIN_END_IDX,
            n_folds=n_folds,
            frozen_params_by_algorithm={
                "lightgbm": {"n_estimators": 5, "num_leaves": 7},
                "xgboost": {"n_estimators": 5, "max_depth": 3},
            },
            val_size=self.VAL_SIZE,
        )

        assert len(records) == n_folds

    def test_fold_count_shared_across_horizons_is_not_special_cased(self):
        """REQ-ATE-015: 폴드 수는 horizon 인자를 받지 않는다(시장 단위 공유값)."""
        import inspect

        signature = inspect.signature(campaign_module._resolve_evaluation_fold_count)
        assert "horizon" not in signature.parameters


class TestComputeFoldEnsembleDegenerateQuantileFallback:
    """리뷰 지적사항: `_compute_fold_ensemble()`의 축퇴 분위수 분포
    (p10==p90) 폴백 confidence=0.5 분기가 기존에 테스트 커버리지가
    없었다(src/analyzer/training/campaign.py `_compute_fold_ensemble`).
    프로덕션 폴백 로직 자체는 수정하지 않는다(테스트 공백 보완만)."""

    def test_degenerate_quantile_row_falls_back_to_neutral_confidence(self):
        # 0번 행: p10==p90(축퇴, sigma=0) → ensemble.compute_confidence()가
        # ValueError를 내며, _compute_fold_ensemble()이 이를 잡아 0.5로 대체.
        # 1번 행: 정상 분위수 분포(비교 대조군).
        lgbm_preds = np.array([0.5, 0.1])
        xgb_preds = np.array([0.3, 0.1])
        p10_preds = np.array([0.2, 0.2])
        p90_preds = np.array([0.2, 0.4])

        _, confidences = campaign_module._compute_fold_ensemble(
            lgbm_preds, xgb_preds, p10_preds, p90_preds
        )

        assert confidences[0] == 0.5
        assert confidences[1] != 0.5


class TestConstantsAndPointCombos:
    def test_named_constants_match_spec_initial_values(self):
        assert CAMPAIGN_OOS_EVALUATION_SPAN_YEARS == 10
        assert CAMPAIGN_TIMEOUT_HOURS == 12.0
        assert CAMPAIGN_OPTUNA_TRIALS == 50
        assert CAMPAIGN_VAL_SIZE_TRADING_DAYS == 5

    def test_point_combos_covers_8_combinations(self):
        assert len(POINT_COMBOS) == len(MARKETS) * len(HORIZONS) * len(POINT_ALGORITHMS)
        assert set(POINT_COMBOS) == {
            (market, horizon, algorithm)
            for market in MARKETS
            for horizon in HORIZONS
            for algorithm in POINT_ALGORITHMS
        }


class TestInitialTrainEndIndex:
    def test_clamped_to_at_least_1_when_span_exceeds_available_dates(self):
        assert _initial_train_end_index(n_dates=100, oos_span_years=10) == 1

    def test_subtracts_span_days_when_sufficient_history(self):
        # 252*1=252일 span, n_dates=1000 -> initial_train_end=748
        assert _initial_train_end_index(n_dates=1000, oos_span_years=1) == 748


class TestResolveTuningSplitUsesOnlyInitialHistory:
    """REQ-ATE-027: 튜닝은 평가 구간 시작 이전 데이터만 사용해야 한다."""

    def test_train_and_val_never_touch_evaluation_span_dates(self):
        panel = _make_synthetic_panel(n_dates=400)
        trade_dates = campaign_module.extract_global_trade_date_axis(panel)
        initial_history_end_idx = _initial_train_end_index(len(trade_dates), oos_span_years=0) + 200
        # oos_span_years=0 -> initial_history_end=len(trade_dates); 의도적으로 작은
        # 초기 이력 구간(200일)만 남기도록 인위적으로 절단해 평가 구간 존재를 보장한다.
        initial_history_end_idx = min(initial_history_end_idx, len(trade_dates) - 50)
        eval_span_start_date = trade_dates[initial_history_end_idx]

        train_df, val_df = resolve_tuning_split(
            panel, trade_dates, initial_history_end_idx, horizon=20
        )

        assert not train_df.empty
        assert not val_df.empty
        assert col(train_df, "trade_date").max() < eval_span_start_date
        assert col(val_df, "trade_date").max() < eval_span_start_date

    def test_purged_walk_forward_split_is_actually_invoked(self):
        panel = _make_synthetic_panel(n_dates=400)
        trade_dates = campaign_module.extract_global_trade_date_axis(panel)
        initial_history_end_idx = 300

        with patch.object(
            campaign_module,
            "purged_walk_forward_split",
            wraps=campaign_module.purged_walk_forward_split,
        ) as spy:
            resolve_tuning_split(panel, trade_dates, initial_history_end_idx, horizon=20)

        spy.assert_called_once()
        # 초기 이력 구간의 날짜 수(300)만이 n_samples로 전달되어야 한다.
        assert spy.call_args.args[0] == initial_history_end_idx


class TestRunCampaignForMarketHorizonThreadsFrozenParams:
    """REQ-ATE-028: 동결 하이퍼파라미터가 모든 폴드 학습 호출에 동일하게 전달된다."""

    def test_frozen_params_identical_across_all_folds(self):
        panel = _make_synthetic_panel(n_dates=260, n_stocks=2)
        frozen_params_by_algorithm = {
            "lightgbm": {"n_estimators": 15, "learning_rate": 0.1, "num_leaves": 7},
            "xgboost": {"n_estimators": 15, "learning_rate": 0.1, "max_depth": 3},
        }

        with patch.object(
            campaign_module, "_fit_point_model", wraps=campaign_module._fit_point_model
        ) as spy:
            records = run_campaign_for_market_horizon(
                panel,
                market="domestic",
                horizon=20,
                initial_train_end_idx=150,
                n_folds=3,
                frozen_params_by_algorithm=frozen_params_by_algorithm,
            )

        assert len(records) == 3
        lgbm_calls = [c for c in spy.call_args_list if c.args[0] == "lightgbm"]
        xgb_calls = [c for c in spy.call_args_list if c.args[0] == "xgboost"]
        assert len(lgbm_calls) == 3
        assert len(xgb_calls) == 3
        assert all(c.args[1] == frozen_params_by_algorithm["lightgbm"] for c in lgbm_calls)
        assert all(c.args[1] == frozen_params_by_algorithm["xgboost"] for c in xgb_calls)

    def test_fold_train_end_sequence_advances_by_val_size(self):
        panel = _make_synthetic_panel(n_dates=260, n_stocks=2)
        frozen_params_by_algorithm = {
            "lightgbm": {"n_estimators": 10},
            "xgboost": {"n_estimators": 10},
        }

        records = run_campaign_for_market_horizon(
            panel,
            market="domestic",
            horizon=20,
            initial_train_end_idx=150,
            n_folds=3,
            frozen_params_by_algorithm=frozen_params_by_algorithm,
        )

        train_ends = [r.train_end for r in records]
        assert train_ends == sorted(train_ends)
        assert len(set(train_ends)) == 3

    def test_timeout_deadline_in_the_past_stops_before_first_fold(self):
        panel = _make_synthetic_panel(n_dates=260, n_stocks=2)
        frozen_params_by_algorithm = {
            "lightgbm": {"n_estimators": 10},
            "xgboost": {"n_estimators": 10},
        }

        records = run_campaign_for_market_horizon(
            panel,
            market="domestic",
            horizon=20,
            initial_train_end_idx=150,
            n_folds=3,
            frozen_params_by_algorithm=frozen_params_by_algorithm,
            timeout_deadline=0.0,
        )

        assert records == []


class TestRunWalkForwardCampaignAssemblesDatasetOncePerMarket:
    """REQ-ATE-022: 시장당 정확히 1회만 데이터셋을 조립한다(모킹 검증)."""

    def test_assemble_market_dataset_called_exactly_once_per_market(self, tmp_path: Path):
        synthetic_panels = {
            market: _make_synthetic_panel(n_dates=50, seed=idx)
            for idx, market in enumerate(MARKETS)
        }

        with (
            patch.object(
                campaign_module.train_module,
                "_assemble_market_dataset",
                side_effect=lambda engine, calendar, market, *a, **kw: synthetic_panels[market],
            ) as assemble_spy,
            patch.object(campaign_module, "fetch_market_calendar", return_value=MagicMock()),
            patch.object(campaign_module, "tune_initial_history_hyperparameters", return_value={}),
            patch.object(campaign_module, "run_campaign_for_market_horizon", return_value=[]),
        ):
            result = run_walk_forward_campaign(
                trainer_engine=MagicMock(),
                calendar_code="KRX",
                cache_dir=tmp_path / "cache",
                data_as_of=date(2026, 8, 17),
                feature_code_version="v1",
                optuna_storage_dir=tmp_path / "optuna",
            )

        assert result.success is True
        assert assemble_spy.call_count == len(MARKETS)
        called_markets = {c.args[2] for c in assemble_spy.call_args_list}
        assert called_markets == set(MARKETS)

    def test_single_combo_failure_does_not_abort_other_combos(self, tmp_path: Path):
        panel = _make_synthetic_panel(n_dates=50)

        def _fail_or_empty(panel_arg, market, horizon, *a, **kw):
            if market == "domestic" and horizon == 20:
                raise RuntimeError("합성 실패")
            return []

        with (
            patch.object(
                campaign_module.train_module, "_assemble_market_dataset", return_value=panel
            ),
            patch.object(campaign_module, "fetch_market_calendar", return_value=MagicMock()),
            patch.object(campaign_module, "tune_initial_history_hyperparameters", return_value={}),
            patch.object(
                campaign_module, "run_campaign_for_market_horizon", side_effect=_fail_or_empty
            ),
        ):
            result = run_walk_forward_campaign(
                trainer_engine=MagicMock(),
                calendar_code="KRX",
                cache_dir=tmp_path / "cache",
                data_as_of=date(2026, 8, 17),
                feature_code_version="v1",
                optuna_storage_dir=tmp_path / "optuna",
            )

        assert result.success is True
        assert ("domestic", 20) in result.errors_by_market_horizon
        assert ("domestic", 60) in result.records_by_market_horizon
        assert ("overseas", 20) in result.records_by_market_horizon


class TestMainCli:
    """M6 Part 0: `main()`은 `run_walk_forward_campaign_and_activate()`를
    호출하도록 배선이 갱신되었다(1차 배포까지 end-to-end 연결) — 신규
    `--summary-report-path` 인자가 추가되었다.

    M5: `--n-trials` 선택적 인자 신설(REQ-ATT-008) — 미지정 시
    `run_walk_forward_campaign_and_activate()`의 `optuna_trials` 파라미터는
    전달되지 않거나 함수 자체 기본값(`CAMPAIGN_OPTUNA_TRIALS`)과 동일해야
    한다(AC-ATT-009, 하위호환 회귀)."""

    def test_main_returns_0_on_success(self, tmp_path: Path):
        with (
            patch.object(campaign_module, "build_trainer_engine", return_value=MagicMock()),
            patch.object(
                campaign_module,
                "run_walk_forward_campaign_and_activate",
                return_value=campaign_module.CampaignActivationResult(
                    campaign_result=campaign_module.CampaignResult(success=True)
                ),
            ),
        ):
            exit_code = main(
                [
                    "--cache-dir",
                    str(tmp_path / "cache"),
                    "--models-root",
                    str(tmp_path / "models"),
                    "--data-as-of",
                    "2026-08-17",
                    "--feature-code-version",
                    "v1",
                    "--optuna-storage-dir",
                    str(tmp_path / "optuna"),
                    "--summary-report-path",
                    str(tmp_path / "summary.md"),
                ]
            )

        assert exit_code == 0

    def test_main_returns_1_on_failure(self, tmp_path: Path):
        with (
            patch.object(campaign_module, "build_trainer_engine", return_value=MagicMock()),
            patch.object(
                campaign_module,
                "run_walk_forward_campaign_and_activate",
                return_value=campaign_module.CampaignActivationResult(
                    campaign_result=campaign_module.CampaignResult(success=False, error="boom")
                ),
            ),
        ):
            exit_code = main(
                [
                    "--cache-dir",
                    str(tmp_path / "cache"),
                    "--models-root",
                    str(tmp_path / "models"),
                    "--data-as-of",
                    "2026-08-17",
                    "--feature-code-version",
                    "v1",
                    "--optuna-storage-dir",
                    str(tmp_path / "optuna"),
                    "--summary-report-path",
                    str(tmp_path / "summary.md"),
                ]
            )

        assert exit_code == 1

    def test_ac_att_009_n_trials_omitted_keeps_optuna_trials_at_function_default(
        self, tmp_path: Path
    ):
        """AC-ATT-009: `--n-trials` 미지정 시, `optuna_trials`는 전달되지
        않거나 함수 자체 기본값(`CAMPAIGN_OPTUNA_TRIALS`)과 동일해야 한다."""
        mock_activate = MagicMock(
            return_value=campaign_module.CampaignActivationResult(
                campaign_result=campaign_module.CampaignResult(success=True)
            )
        )
        with (
            patch.object(campaign_module, "build_trainer_engine", return_value=MagicMock()),
            patch.object(
                campaign_module,
                "run_walk_forward_campaign_and_activate",
                mock_activate,
            ),
        ):
            exit_code = main(
                [
                    "--cache-dir",
                    str(tmp_path / "cache"),
                    "--models-root",
                    str(tmp_path / "models"),
                    "--data-as-of",
                    "2026-08-17",
                    "--feature-code-version",
                    "v1",
                    "--optuna-storage-dir",
                    str(tmp_path / "optuna"),
                    "--summary-report-path",
                    str(tmp_path / "summary.md"),
                ]
            )

        assert exit_code == 0
        _, call_kwargs = mock_activate.call_args
        assert (
            "optuna_trials" not in call_kwargs
            or call_kwargs["optuna_trials"] == CAMPAIGN_OPTUNA_TRIALS
        )

    def test_ac_att_009_n_trials_specified_is_forwarded_to_optuna_trials(self, tmp_path: Path):
        """`--n-trials`를 명시하면 그 값이 `optuna_trials`로 전달된다."""
        mock_activate = MagicMock(
            return_value=campaign_module.CampaignActivationResult(
                campaign_result=campaign_module.CampaignResult(success=True)
            )
        )
        with (
            patch.object(campaign_module, "build_trainer_engine", return_value=MagicMock()),
            patch.object(
                campaign_module,
                "run_walk_forward_campaign_and_activate",
                mock_activate,
            ),
        ):
            exit_code = main(
                [
                    "--cache-dir",
                    str(tmp_path / "cache"),
                    "--models-root",
                    str(tmp_path / "models"),
                    "--data-as-of",
                    "2026-08-17",
                    "--feature-code-version",
                    "v1",
                    "--optuna-storage-dir",
                    str(tmp_path / "optuna"),
                    "--summary-report-path",
                    str(tmp_path / "summary.md"),
                    "--n-trials",
                    "100",
                ]
            )

        assert exit_code == 0
        _, call_kwargs = mock_activate.call_args
        assert call_kwargs["optuna_trials"] == 100


class TestTrainRunIdReachesOptunaTuning:
    """REQ-ATR-022: NAS가 원격 명령에 넣는 `TRAIN_RUN_ID`가 CLI → 진입점 → 튜닝까지
    전달되어, 재시도 시 같은 논리 실행이 끝낸 trial만큼 덜 실행한다(새 CLI 인자 없음,
    REQ-ATR-017)."""

    _CLI_ARGS_SUFFIX = ("--data-as-of", "2026-12-01", "--feature-code-version", "v1")

    def _run_main(self, tmp_path: Path) -> MagicMock:
        with (
            patch.object(campaign_module, "build_trainer_engine", return_value=MagicMock()),
            patch.object(
                campaign_module,
                "run_walk_forward_campaign_and_activate",
                return_value=campaign_module.CampaignActivationResult(
                    campaign_result=campaign_module.CampaignResult(success=True)
                ),
            ) as mock_activate,
        ):
            exit_code = main(
                [
                    "--cache-dir",
                    str(tmp_path / "cache"),
                    "--models-root",
                    str(tmp_path / "models"),
                    "--optuna-storage-dir",
                    str(tmp_path / "optuna"),
                    "--summary-report-path",
                    str(tmp_path / "summary.md"),
                    *self._CLI_ARGS_SUFFIX,
                ]
            )
        assert exit_code == 0
        return mock_activate

    def test_main_forwards_train_run_id_env_as_run_id(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("TRAIN_RUN_ID", "monthly-2026-12-01")

        mock_activate = self._run_main(tmp_path)

        assert mock_activate.call_args.kwargs["run_id"] == "monthly-2026-12-01"

    @pytest.mark.parametrize("env_value", [None, ""], ids=["unset", "empty"])
    def test_main_passes_none_when_train_run_id_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, env_value: str | None
    ):
        if env_value is None:
            monkeypatch.delenv("TRAIN_RUN_ID", raising=False)
        else:
            monkeypatch.setenv("TRAIN_RUN_ID", env_value)

        mock_activate = self._run_main(tmp_path)

        assert mock_activate.call_args.kwargs["run_id"] is None

    def test_entrypoint_forwards_run_id_to_every_tuning_call(self, tmp_path: Path):
        panel = _make_synthetic_panel(n_dates=900)
        with (
            patch.object(
                campaign_module.train_module, "_assemble_market_dataset", return_value=panel
            ),
            patch.object(campaign_module, "fetch_market_calendar", return_value=MagicMock()),
            patch.object(
                campaign_module,
                "tune_initial_history_hyperparameters",
                return_value={"n_estimators": 5},
            ) as tune_spy,
            patch.object(
                campaign_module,
                "run_campaign_for_market_horizon",
                side_effect=lambda *_a, **_kw: _crafted_fold_records(3),
            ),
        ):
            run_walk_forward_campaign_and_activate(
                trainer_engine=MagicMock(),
                calendar_code="KRX",
                cache_dir=tmp_path / "cache",
                models_root=tmp_path / "models",
                data_as_of=date(2026, 12, 1),
                feature_code_version="v1",
                optuna_storage_dir=tmp_path / "optuna",
                summary_report_path=tmp_path / "summary.md",
                oos_span_years=2,
                run_id="monthly-2026-12-01",
            )

        assert tune_spy.call_count == len(POINT_COMBOS)
        assert all(c.kwargs["run_id"] == "monthly-2026-12-01" for c in tune_spy.call_args_list)

    def test_retry_with_same_run_id_runs_only_remaining_trials(self, tmp_path: Path):
        # Arrange — 첫 시도가 목표 3개를 모두 끝낸 상태를 실제 튜닝으로 만든다.
        panel = _make_synthetic_panel(n_dates=900)
        tune_kwargs = {
            "panel": panel,
            "market": "domestic",
            "horizon": 20,
            "algorithm": "lightgbm",
            "storage_dir": tmp_path,
            "trial_count": 3,
            "oos_span_years": 2,
        }
        campaign_module.tune_initial_history_hyperparameters(**tune_kwargs, run_id="run-a")

        # Act — 같은 논리 실행의 재시도, 그리고 다음 달(다른 논리 실행).
        campaign_module.tune_initial_history_hyperparameters(**tune_kwargs, run_id="run-a")
        campaign_module.tune_initial_history_hyperparameters(**tune_kwargs, run_id="run-b")

        # Assert
        study = optuna.load_study(
            study_name="campaign_domestic_20_lightgbm",
            storage=f"sqlite:///{tmp_path / 'optuna_domestic_20.db'}",
        )
        run_ids = [t.user_attrs.get("train_run_id") for t in study.trials]
        assert run_ids.count("run-a") == 3
        assert run_ids.count("run-b") == 3


class TestPart0IntegrationWiring:
    """M6 Part 0: 캠페인 실행 후 `campaign_metrics.py`(JSONL/사이드카)와
    `stabilization.py`(안정화 게이트 + 챔피언 선정)가 실제로 배선되어
    호출됨을 확인한다 — M4 산출물이 M5 산출물과 순환 의존 없이 연결됨."""

    def test_activate_market_horizon_combo_writes_jsonl_and_invokes_stabilization(
        self, tmp_path: Path
    ):
        panel = _make_synthetic_panel(n_dates=260, n_stocks=2)
        frozen_params_by_algorithm = {
            "lightgbm": {"n_estimators": 10},
            "xgboost": {"n_estimators": 10},
        }
        records = run_campaign_for_market_horizon(
            panel,
            market="domestic",
            horizon=20,
            initial_train_end_idx=150,
            n_folds=15,
            frozen_params_by_algorithm=frozen_params_by_algorithm,
        )
        assert len(records) == 15

        models_root = tmp_path / "models"
        jsonl_dir = models_root / "domestic" / "20"

        with (
            patch.object(
                campaign_module.stabilization,
                "evaluate_combo_stabilization",
                wraps=campaign_module.stabilization.evaluate_combo_stabilization,
            ) as stab_spy,
            patch.object(
                campaign_module.stabilization,
                "select_champion_strategy",
                wraps=campaign_module.stabilization.select_champion_strategy,
            ) as champ_spy,
        ):
            outcome = campaign_module.activate_market_horizon_combo(
                panel=panel,
                market="domestic",
                horizon=20,
                fold_records=records,
                jsonl_dir=jsonl_dir,
                models_root=models_root,
                initial_train_end_idx=150,
                n_folds=15,
                frozen_params_by_algorithm=frozen_params_by_algorithm,
                trained_date=date(2026, 8, 17),
            )

        # stabilization.py의 안정화 게이트 함수가 실제로(lgbm+xgb) 2회 호출됨.
        assert stab_spy.call_count == 2
        champ_spy.assert_called_once()

        # campaign_metrics.py의 JSONL 스트림 3개(lgbm/xgb/ensemble)가 실제로
        # 생성되고 15줄씩 기록됨(12개 스트림 중 이 (시장,horizon) 조합분 3개).
        for algorithm in ("lightgbm", "xgboost", "ensemble"):
            jsonl_path = jsonl_dir / campaign_module.campaign_metrics.fold_metrics_jsonl_filename(
                "domestic", 20, algorithm
            )
            assert jsonl_path.exists()
            lines = jsonl_path.read_text(encoding="utf-8").strip().splitlines()
            assert len(lines) == 15

        assert isinstance(outcome, campaign_module.ComboActivationOutcome)
        assert outcome.market == "domestic"
        assert outcome.horizon == 20

    def test_deployment_prohibited_combo_skips_persistence_and_manifest(self, tmp_path: Path):
        """REQ-ATE-047: 안정화 미통과(자격 있는 전략 0개)면 어떤 형태로도
        배포하지 않는다 — 모델 파일/사이드카/활성화 매니페스트 미생성."""
        panel = _make_synthetic_panel(n_dates=260, n_stocks=2)
        frozen_params_by_algorithm = {
            "lightgbm": {"n_estimators": 5},
            "xgboost": {"n_estimators": 5},
        }
        records = run_campaign_for_market_horizon(
            panel,
            market="domestic",
            horizon=20,
            initial_train_end_idx=150,
            n_folds=3,  # 롤링 윈도우(12주/52주) 미충족 — 모든 게이트 FAIL 유도
            frozen_params_by_algorithm=frozen_params_by_algorithm,
        )
        models_root = tmp_path / "models"

        outcome = campaign_module.activate_market_horizon_combo(
            panel=panel,
            market="domestic",
            horizon=20,
            fold_records=records,
            jsonl_dir=models_root / "domestic" / "20",
            models_root=models_root,
            initial_train_end_idx=150,
            n_folds=3,
            frozen_params_by_algorithm=frozen_params_by_algorithm,
            trained_date=date(2026, 8, 17),
        )

        assert outcome.champion_selection.deployment_prohibited is True
        assert outcome.persisted_algorithms == ()
        # 모델 파일이 전혀 생성되지 않아야 한다(models_root 자체는 jsonl로
        # 인해 생성되었을 수 있으나, algorithm 서브디렉토리는 없어야 한다).
        assert not (models_root / "domestic" / "20" / "lightgbm").exists()
        assert not (models_root / "domestic" / "20" / "xgboost").exists()


class TestActivateMarketHorizonComboDeploymentBranch:
    """sync-auditor BLOCKING 결함 수정: `activate_market_horizon_combo()`의
    711~778줄(실제 배포 분기 — 최종 재학습+저장+사이드카+활성화 매니페스트+
    전략 매니페스트)을 GATE-3(52주 롤링) 요구를 충족하는 52개 이상의 합성
    폴드로 실제 실행시킨다."""

    def test_deployment_success_path_persists_model_and_manifests(self, tmp_path: Path):
        panel = _make_synthetic_panel(n_dates=520)
        n_folds = 52
        initial_train_end_idx = 200
        records = _crafted_fold_records(n_folds)
        frozen_params_by_algorithm = {
            "lightgbm": {"n_estimators": 5},
            "xgboost": {"n_estimators": 5},
        }
        models_root = tmp_path / "models"
        jsonl_dir = models_root / "domestic" / "20"

        with (
            patch.object(
                campaign_module.activation_module,
                "promote_activation_manifest",
                wraps=campaign_module.activation_module.promote_activation_manifest,
            ) as promote_spy,
            patch.object(
                campaign_module.activation_module,
                "write_strategy_manifest",
                wraps=campaign_module.activation_module.write_strategy_manifest,
            ) as strategy_spy,
        ):
            outcome = campaign_module.activate_market_horizon_combo(
                panel=panel,
                market="domestic",
                horizon=20,
                fold_records=records,
                jsonl_dir=jsonl_dir,
                models_root=models_root,
                initial_train_end_idx=initial_train_end_idx,
                n_folds=n_folds,
                frozen_params_by_algorithm=frozen_params_by_algorithm,
                trained_date=date(2026, 8, 17),
            )

        # lgbm만 안정화(gate2 실패로 xgb 탈락) -> 챔피언은 lgbm 단독, xgb는
        # 활성화 매니페스트 대상에서 제외된다(REQ-ATE-046).
        assert outcome.champion_selection.deployment_prohibited is False
        assert outcome.champion_selection.champion_algorithm == "lightgbm"
        assert outcome.persisted_algorithms == ("lightgbm",)
        assert outcome.champion_selection.excluded_artifact_algorithms == ("xgboost",)

        # 711줄 이후 실제 배포 분기(모델 저장+사이드카+매니페스트)가 실행됨.
        promote_spy.assert_called_once()
        strategy_spy.assert_called_once()

        model_dir = campaign_module.persistence_module.model_dir(
            models_root, "domestic", 20, "lightgbm"
        )
        model_filename = campaign_module.persistence_module.model_filename(
            "domestic", 20, "lightgbm", date(2026, 8, 17)
        )
        model_path = model_dir / model_filename
        assert model_path.exists()
        assert (model_dir / f"{model_filename}.sha256").exists()
        sidecar_path = campaign_module.campaign_metrics.sidecar_path_for(model_path)
        assert sidecar_path.exists()

        # SPEC-ANALYZER-TRAIN-META-001 REQ-TM-006 회귀 가드: 캠페인 포인트
        # 모델 경로(activate_market_horizon_combo)는 M1의 축소 스키마 도입
        # 이후에도 캠페인 전용 필드를 전부 그대로 기록해야 한다(무변경).
        sidecar_payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        assert "aggregate_metrics" in sidecar_payload
        assert "final_fold_train_row_count" in sidecar_payload
        assert "frozen_hyperparameters" in sidecar_payload
        assert "fold_metrics_jsonl" in sidecar_payload
        assert "feature_columns" in sidecar_payload

        activation_manifest_path = campaign_module.activation_module.activation_manifest_path(
            models_root, "domestic", 20, "lightgbm"
        )
        assert activation_manifest_path.exists()

        strategy_manifest_path = campaign_module.activation_module.strategy_manifest_path(
            models_root, "domestic", 20
        )
        assert strategy_manifest_path.exists()

        # xgboost는 배포 대상에서 제외되었으므로 아티팩트 디렉터리가 없다.
        assert not campaign_module.persistence_module.model_dir(
            models_root, "domestic", 20, "xgboost"
        ).exists()


class TestReqTm006CampaignPointModelSidecarSchemaLock:
    """SPEC-ANALYZER-TRAIN-META-001 M6: REQ-TM-006 회귀 가드 전용 고정 테스트.

    `activate_market_horizon_combo()`가 기록하는 캠페인 포인트 모델
    `.meta.json` 사이드카의 **정확한 최상위 키 집합**과 각 값의 **구조적
    타입**(스냅샷 형태)을 고정한다 — M1(REQ-TM-005 축소 스키마의 Optional
    인자 도입)이 이 FULL 스키마 캠페인 경로의 실제 출력 형태를 바꾸지
    않았음을 증명하는 독립적인 첫 번째 테스트다.

    `TestActivateMarketHorizonComboDeploymentBranch.
    test_deployment_success_path_persists_model_and_manifests()`가 이미
    동일 경로에 부수적으로 4개 키 존재 여부(`in` 단언)를 검사하지만, 그
    테스트의 주 목적은 배포 분기 자체(모델 저장+매니페스트)의 실행
    확인이다. 이 테스트는 그와 달리 사이드카 스키마 **하나만**을 목적으로
    삼는 전용 락(lock) 테스트이며, 다음 두 가지를 추가로 검증해 위
    부수 assertion보다 엄격하다:

    1. 최상위 키 집합이 정확히 일치(초과 키도 회귀로 간주 — `==` 비교,
       `in`이 아님).
    2. 각 값의 구조적 타입(리스트/딕셔너리/스칼라 타입)까지 고정.

    이 테스트는 독립 실행 가능하며(표준 pytest fixture만 사용, 모듈
    레벨 순서 의존 없음) 어떤 다른 테스트의 side effect에도 의존하지
    않는다.
    """

    def test_req_tm_006_campaign_point_model_sidecar_schema_unchanged(self, tmp_path: Path) -> None:
        panel = _make_synthetic_panel(n_dates=520)
        n_folds = 52
        initial_train_end_idx = 200
        records = _crafted_fold_records(n_folds)
        frozen_params_by_algorithm = {
            "lightgbm": {"n_estimators": 5},
            "xgboost": {"n_estimators": 5},
        }
        models_root = tmp_path / "models"
        jsonl_dir = models_root / "domestic" / "20"

        campaign_module.activate_market_horizon_combo(
            panel=panel,
            market="domestic",
            horizon=20,
            fold_records=records,
            jsonl_dir=jsonl_dir,
            models_root=models_root,
            initial_train_end_idx=initial_train_end_idx,
            n_folds=n_folds,
            frozen_params_by_algorithm=frozen_params_by_algorithm,
            trained_date=date(2026, 8, 17),
        )

        model_dir = campaign_module.persistence_module.model_dir(
            models_root, "domestic", 20, "lightgbm"
        )
        model_filename = campaign_module.persistence_module.model_filename(
            "domestic", 20, "lightgbm", date(2026, 8, 17)
        )
        model_path = model_dir / model_filename
        sidecar_path = campaign_module.campaign_metrics.sidecar_path_for(model_path)
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))

        # REQ-TM-006 락: 캠페인 포인트 모델 경로의 최상위 키 집합은
        # M1 이전(FULL 스키마)과 정확히 동일해야 한다 — 초과도 누락도 회귀다.
        assert set(payload.keys()) == {
            "market",
            "horizon",
            "algorithm",
            "feature_columns",
            "aggregate_metrics",
            "final_fold_train_row_count",
            "frozen_hyperparameters",
            "fold_metrics_jsonl",
        }

        # 구조적 타입(값 자체가 아니라 형태) 고정 — REQ-TM-005 축소 스키마의
        # Optional 파라미터 도입이 FULL 경로의 타입 계약을 바꾸지 않았음을
        # 확인한다.
        assert isinstance(payload["market"], str)
        assert isinstance(payload["horizon"], int)
        assert isinstance(payload["algorithm"], str)
        assert isinstance(payload["feature_columns"], list)
        assert all(isinstance(column, str) for column in payload["feature_columns"])
        assert isinstance(payload["final_fold_train_row_count"], int)
        assert isinstance(payload["frozen_hyperparameters"], dict)
        assert isinstance(payload["fold_metrics_jsonl"], str)

        aggregate_metrics = payload["aggregate_metrics"]
        assert isinstance(aggregate_metrics, dict)
        assert set(aggregate_metrics.keys()) == {
            "mean_rank_ic",
            "stddev_rank_ic",
            "icir",
        }
        assert all(
            isinstance(aggregate_metrics[key], float)
            for key in ("mean_rank_ic", "stddev_rank_ic", "icir")
        )


class TestRunWalkForwardCampaignAndActivateEntrypoint:
    """sync-auditor BLOCKING 결함 수정: 최상위 진입점
    `run_walk_forward_campaign_and_activate()`(M6 Part 0) 자체가 실제로
    실행됨을 확인한다 — 데이터셋 조립/튜닝은 최소 모킹하되, 캠페인 결과
    소비(`activate_market_horizon_combo()` 포함)는 실코드 경로로 실행한다."""

    def test_entrypoint_executes_and_activates_all_combos(self, tmp_path: Path):
        panel = _make_synthetic_panel(n_dates=900)

        def _run_campaign_side_effect(
            _panel, _market, _horizon, _initial_train_end_idx, folds, *_a, **_kw
        ):
            return _crafted_fold_records(folds)

        with (
            patch.object(
                campaign_module.train_module,
                "_assemble_market_dataset",
                return_value=panel,
            ) as assemble_spy,
            patch.object(campaign_module, "fetch_market_calendar", return_value=MagicMock()),
            patch.object(
                campaign_module,
                "tune_initial_history_hyperparameters",
                return_value={"n_estimators": 5},
            ),
            patch.object(
                campaign_module,
                "run_campaign_for_market_horizon",
                side_effect=_run_campaign_side_effect,
            ) as run_campaign_spy,
        ):
            result = run_walk_forward_campaign_and_activate(
                trainer_engine=MagicMock(),
                calendar_code="KRX",
                cache_dir=tmp_path / "cache",
                models_root=tmp_path / "models",
                data_as_of=date(2026, 8, 17),
                feature_code_version="v1",
                optuna_storage_dir=tmp_path / "optuna",
                summary_report_path=tmp_path / "summary.md",
                oos_span_years=2,
            )

        assert assemble_spy.call_count == len(MARKETS)
        assert run_campaign_spy.call_count == len(MARKETS) * len(HORIZONS)
        assert result.campaign_result.success is True
        assert result.campaign_result.errors_by_market_horizon == {}

        # 시장x horizon 4개 조합 모두 activate_market_horizon_combo()를
        # 실제로 거쳤다(0% 커버리지였던 최상위 진입점 실행 확인).
        assert len(result.activation_outcomes) == len(MARKETS) * len(HORIZONS)
        for (market, horizon), outcome in result.activation_outcomes.items():
            assert outcome.market == market
            assert outcome.horizon == horizon
            # lgbm 시계열은 GATE-1/2/3을 통과하도록 합성했으므로 조합마다
            # 배포가 실제로 실행된다(실 배포 분기 커버리지 확보).
            assert outcome.persisted_algorithms == ("lightgbm",)
            model_path = campaign_module.persistence_module.model_dir(
                tmp_path / "models", market, horizon, "lightgbm"
            )
            assert model_path.exists()

        assert result.summary_report_path is not None


class TestChampionQuantilePersistence:
    """캠페인 배포 경로(`activate_market_horizon_combo()`)가 챔피언의 포인트
    모델뿐 아니라 confidence 캘리브레이션용 LightGBM 분위수 보조 모델
    (alpha=0.10/0.90)도 챔피언과 동일한 `trained_date`로 저장하는지 검증한다
    — `train.py`(주간 정기 재학습)는 이미 저장하지만 `campaign.py`(월간
    캠페인 1차 배포)는 저장하지 않아, 라이브 NAS의 캠페인 배포 챔피언
    3종(2026-08-19) 전부에 대해 동일 `trained_date`의 분위수 보조 모델이
    존재하지 않는 실측 갭이 있었다."""

    def _persisted_quantile_paths(
        self, models_root: Path, market: str, horizon: int, trained_date: date
    ) -> tuple[Path, Path]:
        q10_name = campaign_module.persistence_module.quantile_model_filename(
            market, horizon, campaign_module.QUANTILE_ALPHAS[0], trained_date
        )
        q90_name = campaign_module.persistence_module.quantile_model_filename(
            market, horizon, campaign_module.QUANTILE_ALPHAS[1], trained_date
        )
        lgbm_dir = campaign_module.persistence_module.model_dir(
            models_root, market, horizon, "lightgbm"
        )
        return lgbm_dir / q10_name, lgbm_dir / q90_name

    def test_champion_xgboost_still_persists_lightgbm_quantile_pair(self, tmp_path: Path):
        """챔피언이 xgboost 단독이어도 lightgbm 분위수 보조 모델 쌍이
        챔피언과 동일한 `trained_date`로 저장되어야 한다 — 라이브에서 관측된
        3종 전부(domestic/60, overseas/20, overseas/60)가 이 케이스다."""
        panel = _make_synthetic_panel(n_dates=520)
        n_folds = 52
        initial_train_end_idx = 200
        records = _crafted_fold_records(n_folds, lgbm_mean=-0.10, xgb_mean=0.20)
        frozen_params_by_algorithm = {
            "lightgbm": {"n_estimators": 5},
            "xgboost": {"n_estimators": 5},
        }
        models_root = tmp_path / "models"
        trained_date = date(2026, 8, 19)

        outcome = campaign_module.activate_market_horizon_combo(
            panel=panel,
            market="domestic",
            horizon=60,
            fold_records=records,
            jsonl_dir=models_root / "domestic" / "60",
            models_root=models_root,
            initial_train_end_idx=initial_train_end_idx,
            n_folds=n_folds,
            frozen_params_by_algorithm=frozen_params_by_algorithm,
            trained_date=trained_date,
        )

        assert outcome.champion_selection.champion_algorithm == "xgboost"
        assert outcome.persisted_algorithms == ("xgboost",)

        q10_path, q90_path = self._persisted_quantile_paths(
            models_root, "domestic", 60, trained_date
        )
        assert q10_path.exists()
        assert q90_path.exists()
        assert q10_path.with_suffix(q10_path.suffix + ".sha256").exists()
        assert q90_path.with_suffix(q90_path.suffix + ".sha256").exists()
        assert campaign_module.persistence_module.verify_model_integrity(
            q10_path, q10_path.with_suffix(q10_path.suffix + ".sha256")
        )
        assert campaign_module.persistence_module.verify_model_integrity(
            q90_path, q90_path.with_suffix(q90_path.suffix + ".sha256")
        )

    def test_champion_quantile_pair_receives_meta_json_sidecar(self, tmp_path: Path):
        """AC-TM-003(SPEC-ANALYZER-TRAIN-META-001 M4): 캠페인 1차 배포
        경로에서 저장되는 분위수(q10/q90) 모델도 `.meta.json` 사이드카를
        받아야 하며, 그 `feature_columns`는 같은 조합의 포인트 모델
        사이드카(`activate_market_horizon_combo()` 경로, REQ-TM-006 무수정
        대상)와 정확히 일치해야 한다(대칭화, research.md §6-2 재현 시나리오
        — 구현 전에는 분위수 사이드카가 존재하지 않는다, RED)."""
        panel = _make_synthetic_panel(n_dates=520)
        n_folds = 52
        initial_train_end_idx = 200
        records = _crafted_fold_records(n_folds, lgbm_mean=-0.10, xgb_mean=0.20)
        frozen_params_by_algorithm = {
            "lightgbm": {"n_estimators": 5},
            "xgboost": {"n_estimators": 5},
        }
        models_root = tmp_path / "models"
        trained_date = date(2026, 8, 19)

        outcome = campaign_module.activate_market_horizon_combo(
            panel=panel,
            market="domestic",
            horizon=20,
            fold_records=records,
            jsonl_dir=models_root / "domestic" / "20",
            models_root=models_root,
            initial_train_end_idx=initial_train_end_idx,
            n_folds=n_folds,
            frozen_params_by_algorithm=frozen_params_by_algorithm,
            trained_date=trained_date,
        )
        assert outcome.persisted_algorithms == ("xgboost",)

        point_model_path = campaign_module.persistence_module.model_dir(
            models_root, "domestic", 20, "xgboost"
        ) / campaign_module.persistence_module.model_filename(
            "domestic", 20, "xgboost", trained_date
        )
        point_sidecar_path = campaign_module.campaign_metrics.sidecar_path_for(point_model_path)
        assert point_sidecar_path.is_file(), (
            "포인트 모델 사이드카는 REQ-TM-006 대상으로 무수정이어야 한다"
        )
        point_payload = json.loads(point_sidecar_path.read_text(encoding="utf-8"))

        q10_path, q90_path = self._persisted_quantile_paths(
            models_root, "domestic", 20, trained_date
        )
        for quantile_path in (q10_path, q90_path):
            sidecar_path = campaign_module.campaign_metrics.sidecar_path_for(quantile_path)
            assert sidecar_path.is_file(), (
                f"분위수 모델({quantile_path.name}) .meta.json 사이드카가 기록되어야 한다"
            )
            payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
            assert payload["feature_columns"] == point_payload["feature_columns"]

    def test_champion_quantile_pair_sidecar_omits_campaign_fold_aggregate_fields(
        self, tmp_path: Path
    ):
        """REQ-TM-005: 분위수 모델은 캠페인 폴드 백테스트로 평가된 적이
        없으므로(포인트 모델만 폴드를 거친다) 그 사이드카는 포인트 모델
        전용 폴드 집계 필드(`aggregate_metrics`/`fold_metrics_jsonl`/
        `final_fold_train_row_count`)를 포함하지 않아야 한다 — 가짜 값으로
        채우지 않는다(B2)."""
        panel = _make_synthetic_panel(n_dates=520)
        n_folds = 52
        initial_train_end_idx = 200
        records = _crafted_fold_records(n_folds, lgbm_mean=0.20, xgb_mean=-0.10)
        frozen_params_by_algorithm = {
            "lightgbm": {"n_estimators": 5},
            "xgboost": {"n_estimators": 5},
        }
        models_root = tmp_path / "models"
        trained_date = date(2026, 8, 17)

        campaign_module.activate_market_horizon_combo(
            panel=panel,
            market="domestic",
            horizon=20,
            fold_records=records,
            jsonl_dir=models_root / "domestic" / "20",
            models_root=models_root,
            initial_train_end_idx=initial_train_end_idx,
            n_folds=n_folds,
            frozen_params_by_algorithm=frozen_params_by_algorithm,
            trained_date=trained_date,
        )

        q10_path, _q90_path = self._persisted_quantile_paths(
            models_root, "domestic", 20, trained_date
        )
        sidecar_path = campaign_module.campaign_metrics.sidecar_path_for(q10_path)
        payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
        assert "aggregate_metrics" not in payload
        assert "fold_metrics_jsonl" not in payload
        assert "final_fold_train_row_count" not in payload
        assert payload.get("frozen_hyperparameters") == {"n_estimators": 5}

    def test_champion_lightgbm_persists_quantile_pair_exactly_once(self, tmp_path: Path):
        """챔피언이 lightgbm이면(`algorithms_to_persist`가 이미 "lightgbm"을
        포함) 분위수 보조 모델 쌍이 정확히 1회만 저장되어야 한다 — 조합당
        1회이지 `algorithms_to_persist` 반복마다가 아니다."""
        panel = _make_synthetic_panel(n_dates=520)
        n_folds = 52
        initial_train_end_idx = 200
        records = _crafted_fold_records(n_folds, lgbm_mean=0.20, xgb_mean=-0.10)
        frozen_params_by_algorithm = {
            "lightgbm": {"n_estimators": 5},
            "xgboost": {"n_estimators": 5},
        }
        models_root = tmp_path / "models"
        trained_date = date(2026, 8, 17)

        with patch.object(
            campaign_module,
            "train_and_persist_champion_quantiles",
            wraps=campaign_module.train_and_persist_champion_quantiles,
        ) as quantiles_spy:
            outcome = campaign_module.activate_market_horizon_combo(
                panel=panel,
                market="domestic",
                horizon=20,
                fold_records=records,
                jsonl_dir=models_root / "domestic" / "20",
                models_root=models_root,
                initial_train_end_idx=initial_train_end_idx,
                n_folds=n_folds,
                frozen_params_by_algorithm=frozen_params_by_algorithm,
                trained_date=trained_date,
            )

        assert outcome.champion_selection.champion_algorithm == "lightgbm"
        assert outcome.persisted_algorithms == ("lightgbm",)
        quantiles_spy.assert_called_once()

        q10_path, q90_path = self._persisted_quantile_paths(
            models_root, "domestic", 20, trained_date
        )
        assert q10_path.exists()
        assert q90_path.exists()

    def test_deployment_prohibited_combo_skips_quantile_persistence(self, tmp_path: Path):
        """배포 자체가 금지된 조합은 분위수 보조 모델도 저장하지 않는다 —
        REQ-ATE-047 배포 금지 불변식이 분위수 저장에도 동일하게 적용된다."""
        panel = _make_synthetic_panel(n_dates=260, n_stocks=2)
        frozen_params_by_algorithm = {
            "lightgbm": {"n_estimators": 5},
            "xgboost": {"n_estimators": 5},
        }
        records = run_campaign_for_market_horizon(
            panel,
            market="domestic",
            horizon=20,
            initial_train_end_idx=150,
            n_folds=3,
            frozen_params_by_algorithm=frozen_params_by_algorithm,
        )
        models_root = tmp_path / "models"

        outcome = campaign_module.activate_market_horizon_combo(
            panel=panel,
            market="domestic",
            horizon=20,
            fold_records=records,
            jsonl_dir=models_root / "domestic" / "20",
            models_root=models_root,
            initial_train_end_idx=150,
            n_folds=3,
            frozen_params_by_algorithm=frozen_params_by_algorithm,
            trained_date=date(2026, 8, 17),
        )

        assert outcome.champion_selection.deployment_prohibited is True
        assert not (models_root / "domestic" / "20" / "lightgbm").exists()


class TestTrainAndPersistChampionQuantiles:
    """`train_and_persist_champion_quantiles()` 단위 동작 — 최종 폴드 학습
    구간을 재사용해 alpha=0.10/0.90 LightGBM 분위수 모델을 학습·저장한다."""

    def test_persists_two_models_with_matching_trained_date_and_alpha_filenames(
        self, tmp_path: Path
    ):
        panel = _make_synthetic_panel(n_dates=520)
        models_root = tmp_path / "models"
        trained_date = date(2026, 8, 19)

        q10_saved, q90_saved = campaign_module.train_and_persist_champion_quantiles(
            panel,
            "domestic",
            20,
            initial_train_end_idx=200,
            n_folds=52,
            frozen_lgbm_params={"n_estimators": 5},
            models_root=models_root,
            trained_date=trained_date,
        )

        assert q10_saved.model_path.exists()
        assert q90_saved.model_path.exists()
        assert q10_saved.model_path.name.endswith("_q10.txt")
        assert q90_saved.model_path.name.endswith("_q90.txt")
        assert q10_saved.model_path.parent == q90_saved.model_path.parent
        assert (
            campaign_module.persistence_module.model_dir(models_root, "domestic", 20, "lightgbm")
            == q10_saved.model_path.parent
        )

    def test_persisted_quantile_models_receive_meta_json_sidecar_with_feature_columns(
        self, tmp_path: Path
    ):
        """AC-TM-003(SPEC-ANALYZER-TRAIN-META-001 M4): 함수 단위로도
        q10/q90 각각에 `.meta.json`이 기록되고, `feature_columns`가
        `_split_features_and_labels()` 산출(`["KMID"]`)과 정확히 일치해야
        한다 — 구현 전에는 어떤 경로에서도 사이드카가 존재하지 않는다
        (research.md §3, RED)."""
        panel = _make_synthetic_panel(n_dates=520)
        models_root = tmp_path / "models"
        trained_date = date(2026, 8, 19)

        q10_saved, q90_saved = campaign_module.train_and_persist_champion_quantiles(
            panel,
            "domestic",
            20,
            initial_train_end_idx=200,
            n_folds=52,
            frozen_lgbm_params={"n_estimators": 5},
            models_root=models_root,
            trained_date=trained_date,
        )

        for saved in (q10_saved, q90_saved):
            sidecar_path = campaign_module.campaign_metrics.sidecar_path_for(saved.model_path)
            assert sidecar_path.is_file(), (
                f"분위수 모델({saved.model_path.name}) .meta.json 사이드카가 기록되어야 한다"
            )
            payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
            assert payload["feature_columns"] == ["KMID"]
