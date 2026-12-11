"""기동 배선의 회수·재시도 연결 테스트 (SPEC-ANALYZER-TRAIN-RECOVERY-001 M2).

- AC-ATR-002: 기동 시 판정은 백그라운드에서 돌고, 판정용 SSH보다 WoL이 먼저다.
- AC-ATR-003: 실행 기록을 쓸 수 없으면 첫 시도만 1회 돌고 `run_record` 실패가 남는다.
- AC-ATR-018: 운영 배선의 주간 시도는 매번 게이트 함수를 넘긴다.
"""

import asyncio
import threading
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

import pytest
from prometheus_client import CollectorRegistry

from analyzer.api import main as main_module
from analyzer.orchestration.config import AutomationConfig
from analyzer.orchestration.metrics import TRAINING_RUN_TOTAL_NAME, TrainingMetrics
from analyzer.orchestration.recovery import RecoveryCoordinator, compute_deadline
from analyzer.orchestration.run_record import (
    FinalResult,
    RemoteJob,
    RunPhase,
    RunRecord,
    RunRecordStore,
)
from analyzer.orchestration.runner import RunOutcome
from analyzer.orchestration.scheduler import (
    DAILY_STALENESS_CHECK_JOB_ID,
    MONTHLY_OPTUNA_TUNING_JOB_ID,
    WEEKLY_FULL_RETRAIN_JOB_ID,
    SchedulerRegistry,
)
from analyzer.orchestration.ssh_dispatch import CommandResult

KST = ZoneInfo("Asia/Seoul")
_THREAD_WAIT_SECONDS = 5.0


def _config(tmp_path: Path, *, run_record_dir: Path | None) -> AutomationConfig:
    return AutomationConfig(
        target_mac_address="AA:BB:CC:DD:EE:FF",
        ssh_host="macbook.local",
        ssh_port=22,
        ssh_username="dispatch",
        ssh_private_key_path=tmp_path / "dispatch_key",
        known_hosts_path=tmp_path / "known_hosts",
        db_tunnel_host="nas-host",
        db_tunnel_port=22,
        db_tunnel_username="db_tunnel",
        db_tunnel_private_key_path=tmp_path / "db_tunnel_key",
        db_tunnel_local_port=3306,
        db_tunnel_remote_port=3306,
        weekly_timeout_seconds=14400,
        monthly_timeout_seconds=50400,
        staleness_threshold_days=28,
        staging_models_root=tmp_path / "staging",
        active_models_root=tmp_path / "models",
        container_models_root=tmp_path / "container-models",
        cache_dir=tmp_path / "cache",
        calendar_code="KRX",
        feature_code_version="v1",
        mount_script_path=tmp_path / "mount.sh",
        python_executable_path=tmp_path / "python",
        mysql_database="aaa",
        mysql_trainer_password="trainer-secret",
        trainer_log_base_dir=tmp_path / "logs",
        monthly_optuna_storage_dir=tmp_path / "optuna",
        monthly_summary_report_path=tmp_path / "summary.json",
        run_record_dir=run_record_dir,
        completion_record_dir=Path("/mac/completion"),
    )


class _IdleMacConnection:
    """원격 작업이 하나도 없는 맥북. 판별 명령에는 '없음'(1)으로 답한다."""

    def __init__(self, **_kwargs: object) -> None:
        pass

    def connect(self) -> None:
        pass

    def exec_command(
        self,
        command: str,
        timeout_seconds: float,
        *,
        on_output_line: Callable[[str], None] | None = None,
    ) -> CommandResult:
        return CommandResult(exit_code=1)

    def close(self) -> None:
        pass


class _AlwaysWol:
    def send(self, mac_address: str) -> bool:
        return True


def _failures(registry: CollectorRegistry, stage: str) -> float:
    value = registry.get_sample_value(
        TRAINING_RUN_TOTAL_NAME, {"stage": stage, "outcome": "failure"}
    )
    return value or 0.0


def _weekly_callback(mock_scheduler: MagicMock) -> Callable[[], None]:
    for call in mock_scheduler.add_job.call_args_list:
        if call.kwargs.get("id") == WEEKLY_FULL_RETRAIN_JOB_ID:
            return call.args[0]
    raise AssertionError("weekly job not registered")


class TestRunRecordUnavailable:
    """AC-ATR-003."""

    def test_first_attempt_runs_once_and_operator_is_notified(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        registry = CollectorRegistry()
        metrics = TrainingMetrics(registry=registry)
        config = _config(tmp_path, run_record_dir=tmp_path / "missing-volume")
        calls: list[dict[str, object]] = []

        def _fake_run_training(**kwargs: object) -> RunOutcome:
            calls.append(kwargs)
            return RunOutcome(success=True, promoted=True)

        monkeypatch.setattr(main_module, "run_training", _fake_run_training)
        monkeypatch.setattr(main_module, "build_gate_promotion_fn", lambda **_: lambda _m: {})
        coordinator = main_module.build_recovery_coordinator(config=config, metrics=metrics)
        mock_scheduler = MagicMock()
        scheduler = SchedulerRegistry(scheduler=mock_scheduler)

        main_module.wire_weekly_retrain_job(
            scheduler, config=config, metrics=metrics, coordinator=coordinator
        )
        main_module.wire_daily_staleness_check_job(scheduler, config=config, metrics=metrics)
        main_module.wire_monthly_optuna_tuning_job(
            scheduler, config=config, metrics=metrics, coordinator=coordinator
        )
        coordinator.resume_pending()  # 기동 판정(목록 읽기 실패)
        _weekly_callback(mock_scheduler)()

        assert len(calls) == 1
        assert "stage_listener" not in calls[0]  # 기존 첫 시도 경로 그대로
        assert _failures(registry, "run_record") >= 1
        assert scheduler.registered_jobs() == [
            WEEKLY_FULL_RETRAIN_JOB_ID,
            DAILY_STALENESS_CHECK_JOB_ID,
            MONTHLY_OPTUNA_TUNING_JOB_ID,
        ]


class TestRecordedWeeklyFire:
    """AC-ATR-018: 운영 배선의 주간 시도는 게이트 함수와 시도 번호를 넘긴다."""

    def test_weekly_fire_goes_through_coordinator_with_gate(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        metrics = TrainingMetrics(registry=CollectorRegistry())
        record_dir = tmp_path / "run-records"
        record_dir.mkdir()
        config = _config(tmp_path, run_record_dir=record_dir)
        calls: list[dict[str, object]] = []
        gate_attempts: list[str] = []

        def _fake_run_training(**kwargs: object) -> RunOutcome:
            calls.append(kwargs)
            return RunOutcome(success=True, promoted=True)

        gate_signal_flags: list[object] = []

        def _fake_gate(**kwargs: object):
            gate_attempts.append(str(kwargs["attempt_id"]))
            gate_signal_flags.append(kwargs.get("emit_failure_signal", True))
            return lambda _m: {}

        monkeypatch.setattr(main_module, "run_training", _fake_run_training)
        monkeypatch.setattr(main_module, "build_gate_promotion_fn", _fake_gate)
        monkeypatch.setattr(main_module, "ParamikoSshConnection", _IdleMacConnection)
        monkeypatch.setattr(main_module, "UdpBroadcastWolSender", _AlwaysWol)
        coordinator = main_module.build_recovery_coordinator(
            config=config, metrics=metrics, sleep_fn=lambda _s: None
        )
        mock_scheduler = MagicMock()
        main_module.wire_weekly_retrain_job(
            SchedulerRegistry(scheduler=mock_scheduler),
            config=config,
            metrics=metrics,
            coordinator=coordinator,
        )

        _weekly_callback(mock_scheduler)()

        assert len(calls) == 1
        run_id = str(calls[0]["run_id"])
        assert calls[0]["promotion_gate_fn"] is not None
        assert calls[0]["attempt_number"] == 1
        assert calls[0]["stage_listener"] is not None
        assert calls[0]["params_from_active_meta"] == config.active_models_root
        assert gate_attempts == [f"{run_id}-a1"]
        # design.md §12: 코디네이터 경로의 실패 신호는 코디네이터만 남긴다.
        assert calls[0]["emit_failure_signal"] is False
        assert gate_signal_flags == [False]
        record = RunRecordStore(record_dir).load(run_id)
        assert record is not None
        assert record.final_result is FinalResult.SUCCEEDED


class _BlockingMac:
    """연결이 풀려날 때까지 막혀 있는 맥북. 풀리면 연결은 실패한다."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.connect_started = threading.Event()
        self.release = threading.Event()

    def connection(self) -> _BlockingConnection:
        return _BlockingConnection(self)

    def send(self, mac_address: str) -> bool:
        self.events.append("wol")
        return True


class _BlockingConnection:
    def __init__(self, mac: _BlockingMac) -> None:
        self._mac = mac

    def connect(self) -> None:
        self._mac.events.append("connect")
        self._mac.connect_started.set()
        self._mac.release.wait(_THREAD_WAIT_SECONDS)
        raise ConnectionError("unreachable (fake)")

    def exec_command(
        self,
        command: str,
        timeout_seconds: float,
        *,
        on_output_line: Callable[[str], None] | None = None,
    ) -> CommandResult:
        raise AssertionError("connect never succeeds")

    def close(self) -> None:
        pass


class TestNonBlockingStartup:
    """AC-ATR-002."""

    def test_resume_runs_in_background_and_wol_precedes_ssh(self, tmp_path: Path):
        record_dir = tmp_path / "run-records"
        record_dir.mkdir()
        config = _config(tmp_path, run_record_dir=record_dir)
        store = RunRecordStore(record_dir)
        dispatched_at = datetime(2026, 11, 29, 1, 0, tzinfo=KST)
        store.save(
            RunRecord(
                run_id="pendingrun",
                run_kind="weekly",
                data_as_of=date(2026, 11, 28),
                phase=RunPhase.REMOTE_RUNNING,
                attempt_count=1,
                remote_job=RemoteJob(kind="train", attempt_number=1, dispatched_at=dispatched_at),
                next_attempt_at=None,
                deadline=compute_deadline("weekly", dispatched_at.date()),
                recorded_success_combos=frozenset(),
                final_result=None,
            )
        )
        mac = _BlockingMac()
        dispatches: list[int] = []
        coordinator = RecoveryCoordinator(
            config=config,
            metrics=TrainingMetrics(registry=CollectorRegistry()),
            store=store,
            wol_sender=mac,
            connection_factory=mac.connection,
            weekly_attempt_fn=lambda *_a: dispatches.append(1) or RunOutcome(success=True),
            monthly_attempt_fn=lambda *_a: None,
            gate_fn_factory=lambda *_a: lambda _m: {},
            gate_timeout_seconds=7200.0,
            time_fn=(dispatched_at + timedelta(hours=1)).timestamp,
            sleep_fn=lambda _s: None,
            ssh_max_retries=1,
        )

        coordinator.start_resume()  # 판정이 막혀 있어도 곧바로 돌아온다

        assert mac.connect_started.wait(_THREAD_WAIT_SECONDS)
        assert mac.events[:2] == ["wol", "connect"]
        assert dispatches == []
        mac.release.set()
        for _ in range(100):
            loaded = store.load("pendingrun")
            if loaded is not None and loaded.is_finished:
                break
            threading.Event().wait(0.05)
        loaded = store.load("pendingrun")
        assert loaded is not None
        assert loaded.final_result is FinalResult.GAVE_UP_SSH
        assert dispatches == []

    def test_run_starts_resume_before_serving_and_stops_it_on_shutdown(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        order: list[str] = []

        class _Coordinator:
            def start_resume(self) -> None:
                order.append("resume")

            def stop(self) -> None:
                order.append("stop")

        class _Consumer:
            def __init__(self, **_kwargs: object) -> None:
                pass

            async def start(self) -> None:
                order.append("consumer")
                await asyncio.sleep(3600)

        class _Scheduler(MagicMock):
            def shutdown(self, wait: bool = True) -> None:
                order.append("scheduler_shutdown")

        async def _serve(_self: object) -> None:
            await asyncio.sleep(0)
            order.append("serve")

        for name in (
            "get_automation_config",
            "get_inference_config",
            "TrainingMetrics",
            "wire_weekly_retrain_job",
            "wire_daily_staleness_check_job",
            "wire_monthly_optuna_tuning_job",
            "_bootstrap_prometheus_multiproc_dir",
            "_warm_start_inference_last_cycle",
            "create_app",
        ):
            monkeypatch.setattr(main_module, name, MagicMock())
        monkeypatch.setattr(main_module, "build_recovery_coordinator", lambda **_: _Coordinator())
        monkeypatch.setattr(main_module, "SchedulerRegistry", _Scheduler)
        monkeypatch.setattr(main_module, "StreamConsumer", _Consumer)
        monkeypatch.setattr(main_module.uvicorn.Server, "serve", _serve)

        asyncio.run(main_module.run())

        assert order.index("resume") < order.index("serve")
        assert "consumer" in order
        assert order.index("stop") < order.index("scheduler_shutdown")


class TestMonthlyRecordedFire:
    def test_monthly_fire_goes_through_coordinator(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        metrics = TrainingMetrics(registry=CollectorRegistry())
        record_dir = tmp_path / "run-records"
        record_dir.mkdir()
        config = _config(tmp_path, run_record_dir=record_dir)
        calls: list[dict[str, object]] = []

        def _fake_monthly(**kwargs: object) -> None:
            calls.append(kwargs)

        monkeypatch.setattr(main_module, "execute_monthly_campaign_run", _fake_monthly)
        monkeypatch.setattr(main_module, "ParamikoSshConnection", _IdleMacConnection)
        monkeypatch.setattr(main_module, "UdpBroadcastWolSender", _AlwaysWol)
        coordinator = main_module.build_recovery_coordinator(
            config=config, metrics=metrics, sleep_fn=lambda _s: None
        )
        mock_scheduler = MagicMock()
        main_module.wire_monthly_optuna_tuning_job(
            SchedulerRegistry(scheduler=mock_scheduler),
            config=config,
            metrics=metrics,
            coordinator=coordinator,
        )
        callback = mock_scheduler.add_job.call_args.args[0]

        callback()

        assert len(calls) == 1
        assert calls[0]["attempt_number"] == 1
        assert calls[0]["stage_listener"] is not None
        assert calls[0]["emit_failure_signal"] is False
        record = RunRecordStore(record_dir).load(str(calls[0]["run_id"]))
        assert record is not None
        assert record.final_result is FinalResult.SUCCEEDED
