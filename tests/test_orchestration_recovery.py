"""학습 논리 실행의 판정·대기·재시도 테스트 (SPEC-ANALYZER-TRAIN-RECOVERY-001 M2·M3·M6).

맥북 쪽은 명령 문자열을 보고 답하는 가짜(`_FakeMac`) 하나로 흉내 낸다. 주간·월간 시도는
실제 `execute_scheduled_training_run()`·`execute_monthly_campaign_run()`·
`build_gate_promotion_fn()`을 그 가짜 위에서 돌리므로, 실행 기록 갱신과 원격 명령의
순서가 운영 경로와 같다. 시계는 `_Clock`이 쥐고 긴 대기(`wait_fn`)만 시계를 움직인다.
"""

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest
from prometheus_client import CollectorRegistry

from analyzer.common.logging import JsonFormatter
from analyzer.orchestration.config import AutomationConfig
from analyzer.orchestration.gate_adapter import build_gate_promotion_fn
from analyzer.orchestration.metrics import RANK_IC_NAME, TRAINING_RUN_TOTAL_NAME, TrainingMetrics
from analyzer.orchestration.monthly_dispatch import execute_monthly_campaign_run
from analyzer.orchestration.promotion_gate import PromotionVerdict
from analyzer.orchestration.recovery import (
    MAX_ATTEMPTS,
    RETRY_INTERVAL,
    PromotionGateFn,
    RecoveryCoordinator,
    compute_deadline,
)
from analyzer.orchestration.run_record import (
    FinalResult,
    RemoteJob,
    RunPhase,
    RunRecord,
    RunRecordStore,
    RunRecordStoreError,
    StageListener,
)
from analyzer.orchestration.runner import RunOutcome, execute_scheduled_training_run
from analyzer.orchestration.ssh_dispatch import CommandResult
from analyzer.training.gate import serialize_verdicts

KST = ZoneInfo("Asia/Seoul")
RUN_ID = "weeklyrun01"
MONTHLY_RUN_ID = "monthlyrun01"
SATURDAY = date(2026, 11, 28)
SUNDAY_FIRE = datetime(2026, 11, 29, 1, 0, tzinfo=KST)
GATE_TIMEOUT = 2 * 60 * 60.0
_ATTEMPT_PATTERN = re.compile(r"TRAIN_ATTEMPT_ID=([A-Za-z0-9_-]+)")
_MERGED_PATTERN = re.compile(r"--(no-)?merged-to-active")
_MOUNT_GUARD = r"/mac/mount\.sh(?P<quiet> >/dev/null 2>&1)? \|\| exit (?P<code>\d+); "
_MOUNT_GUARD_PATTERN = re.compile(f"^{_MOUNT_GUARD}")
_COMPLETION_READ_PATTERN = re.compile(f"^(?:{_MOUNT_GUARD})?cat (?P<path>\\S+)$")
_MOUNT_SCRIPT_LINE = "already mounted: /mac/mnt"
"""운영 마운트 스크립트가 성공할 때 출력에 쓰는 줄의 형태. 버리지 않으면 같은 세션의
다른 출력과 섞인다."""


def _config(tmp_path: Path) -> AutomationConfig:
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
        weekly_timeout_seconds=4 * 60 * 60,
        monthly_timeout_seconds=14 * 60 * 60,
        staleness_threshold_days=28,
        staging_models_root=Path("/mac/staging"),
        active_models_root=Path("/mac/models"),
        container_models_root=tmp_path / "container-models",
        cache_dir=Path("/mac/cache"),
        calendar_code="KRX",
        feature_code_version="v1",
        mount_script_path=Path("/mac/mount.sh"),
        python_executable_path=Path("/mac/.venv/bin/python"),
        mysql_database="aaa",
        mysql_trainer_password="trainer-secret",
        trainer_log_base_dir=Path("/mac/logs"),
        monthly_optuna_storage_dir=Path("/mac/optuna"),
        monthly_summary_report_path=Path("/mac/reports/summary.json"),
        run_record_dir=tmp_path / "run-records",
        completion_record_dir=Path("/mac/completion"),
    )


_MAX_CLOCK_READS = 20_000
"""코디네이터가 시계를 읽는 횟수 상한. 대기 없이 같은 판정을 되풀이하는 결함은 대기 횟수
상한에 걸리지 않으므로 이쪽에서 잡는다."""

_MAX_WAITS = 2_000
"""긴 대기 횟수 상한. 가장 긴 정상 시나리오(월간 막힘 18시간, 15분 간격)도 100회 안쪽이다."""

_MAX_SPAWNED_RUNS = 200
"""`run_spawned()`가 실행하는 넘겨받은 구동 수 상한."""


class _RunawayDriver(BaseException):
    """구동 루프가 끝나지 않는다. 코디네이터의 `except Exception`에 삼켜지지 않도록
    `BaseException`에서 파생한다 — 결함이 있으면 테스트가 멈추지 않고 실패한다."""


class _Clock:
    """긴 대기(`wait_fn`)만 시계를 움직인다. 각 대기 뒤 `hooks`를 시각 순으로 실행한다.

    읽기·대기 횟수가 상한을 넘으면 `_RunawayDriver`로 테스트를 끝낸다."""

    def __init__(self, start: datetime) -> None:
        self.now = start
        self.waits: list[float] = []
        self.hooks: list[tuple[datetime, Callable[[], None]]] = []
        self.reads = 0

    def time(self) -> float:
        self.reads += 1
        if self.reads > _MAX_CLOCK_READS:
            raise _RunawayDriver(
                f"시계를 {_MAX_CLOCK_READS}회 넘게 읽었습니다 — 판정이 끝나지 않습니다"
            )
        return self.now.timestamp()

    def wait(self, seconds: float) -> bool:
        if len(self.waits) >= _MAX_WAITS:
            raise _RunawayDriver(f"{_MAX_WAITS}회 넘게 기다렸습니다 — 최종 결과에 이르지 않습니다")
        self.waits.append(seconds)
        self.now += timedelta(seconds=seconds)
        due = [hook for hook in self.hooks if hook[0] <= self.now]
        for hook in due:
            self.hooks.remove(hook)
            hook[1]()
        return False

    def set(self, moment: datetime) -> None:
        self.now = moment


@dataclass
class _FakeMac:
    """맥북 원격 셸 흉내. 실행된 원격 작업을 `events`에 순서대로 남긴다."""

    clock: _Clock
    train_exit_codes: list[int] = field(default_factory=list)
    campaign_exit_codes: list[int] = field(default_factory=list)
    gate_results: list[CommandResult | list[PromotionVerdict]] = field(default_factory=list)
    train_timed_out: bool = False
    campaign_timed_out: bool = False
    attempt_probe_exit: int | None = None
    any_job_alive: Callable[[], bool] = lambda: False
    running_commands: list[str] = field(default_factory=list)
    alive_attempts: set[str] = field(default_factory=set)
    completion: dict[str, str] = field(default_factory=dict)
    staging_present: bool = False
    mount_lost: bool = False
    """SMB 공유가 풀려 있고 마운트 스크립트도 다시 붙이지 못한다. 공유 아래 경로는
    `test -d`에 없는 것처럼 보인다."""
    connect_fails: bool = False
    connect_ok_count: int | None = None
    events: list[tuple[str, ...]] = field(default_factory=list)
    on_train: Callable[[str], None] | None = None
    on_completion_read: Callable[[], None] | None = None
    """완료 기록을 (마운트된 공유에서) 읽은 직후 1회 부른다."""

    def connection(self) -> _FakeConnection:
        return _FakeConnection(self)

    def count(self, name: str) -> int:
        return sum(1 for event in self.events if event[0] == name)

    def times(self, name: str) -> list[datetime]:
        return [datetime.fromisoformat(event[-1]) for event in self.events if event[0] == name]


class _FakeConnection:
    def __init__(self, mac: _FakeMac) -> None:
        self._mac = mac

    def connect(self) -> None:
        mac = self._mac
        mac.events.append(("connect", mac.clock.now.isoformat()))
        if mac.connect_ok_count is not None:
            if mac.connect_ok_count <= 0:
                raise ConnectionError("unreachable (fake)")
            mac.connect_ok_count -= 1
        if mac.connect_fails:
            raise ConnectionError("unreachable (fake)")

    def exec_command(
        self,
        command: str,
        timeout_seconds: float,
        *,
        on_output_line: Callable[[str], None] | None = None,
    ) -> CommandResult:
        mac = self._mac
        stamp = mac.clock.now.isoformat()
        match = _ATTEMPT_PATTERN.search(command)
        attempt_id = match.group(1) if match else ""
        if command.startswith("pgrep -f '[a]nalyzer"):
            mac.events.append(("probe_any", stamp))
            pattern = command.split("'")[1]
            busy = mac.any_job_alive() or any(re.search(pattern, c) for c in mac.running_commands)
            return CommandResult(exit_code=0 if busy else 1)
        if command.startswith("pgrep -f 'TRAIN_ATTEMPT_ID="):
            target = re.sub(r"\[(.)\]", r"\1", command.split("=", 1)[1]).strip(" '")
            mac.events.append(("probe_attempt", target, stamp))
            if mac.attempt_probe_exit is not None:
                return CommandResult(exit_code=mac.attempt_probe_exit)
            return CommandResult(exit_code=0 if target in mac.alive_attempts else 1)
        read = _COMPLETION_READ_PATTERN.match(command)
        if read is not None:
            name = Path(read.group("path").strip("'")).stem
            mac.events.append(("read_completion", name, stamp))
            code = read.group("code")
            if mac.mount_lost:
                # 공유 아래의 기록은 보이지 않는다. 마운트 확인을 앞에 두면 그 실패 코드로 끝난다.
                return CommandResult(exit_code=int(code) if code else 1)
            if code and not read.group("quiet") and on_output_line is not None:
                on_output_line(_MOUNT_SCRIPT_LINE)
            if name not in mac.completion:
                return CommandResult(exit_code=1)
            if on_output_line is not None:
                on_output_line(mac.completion[name])
            if mac.on_completion_read is not None:
                hook, mac.on_completion_read = mac.on_completion_read, None
                hook()
            return CommandResult(exit_code=0)
        if "test -d " in command and "analyzer.training" not in command:
            mac.events.append(("probe_staging", stamp))
            mount_guard = _MOUNT_GUARD_PATTERN.match(command)
            if mac.mount_lost:
                # 마운트 스크립트를 앞에 두면 그 실패가 지정한 종료코드로 끝난다.
                return CommandResult(exit_code=int(mount_guard.group("code")) if mount_guard else 1)
            return CommandResult(exit_code=0 if mac.staging_present else 1)
        if "cp -a" in command:
            mac.events.append(("promote", stamp))
            mac.staging_present = False
            return CommandResult(exit_code=0)
        if "-m analyzer.training.train" in command:
            mac.events.append(("train", attempt_id, stamp))
            if mac.on_train is not None:
                mac.on_train(attempt_id)
            if mac.train_timed_out:
                return CommandResult(exit_code=-1, timed_out=True)
            exit_code = mac.train_exit_codes.pop(0) if mac.train_exit_codes else 0
            if exit_code == 0:
                mac.staging_present = True
            return CommandResult(exit_code=exit_code)
        if "-m analyzer.training.campaign" in command:
            mac.events.append(("campaign", attempt_id, stamp))
            if mac.campaign_timed_out:
                return CommandResult(exit_code=-1, timed_out=True)
            exit_code = mac.campaign_exit_codes.pop(0) if mac.campaign_exit_codes else 0
            return CommandResult(exit_code=exit_code)
        if "-m analyzer.training.gate" in command:
            merged = _MERGED_PATTERN.search(command)
            merged_flag = "no" if merged is not None and merged.group(1) else "yes"
            mac.events.append(("gate", attempt_id, merged_flag, stamp))
            result = mac.gate_results.pop(0) if mac.gate_results else [_verdict()]
            if isinstance(result, CommandResult):
                return result
            if on_output_line is not None:
                on_output_line(serialize_verdicts({_key(v): v for v in result}))
            return CommandResult(exit_code=0)
        raise AssertionError(f"예상하지 못한 원격 명령: {command}")

    def close(self) -> None:
        pass


class _FakeWol:
    def __init__(self, mac: _FakeMac, *, fails: bool = False) -> None:
        self._mac = mac
        self.fails = fails
        self.sends = 0
        self.failing_sends: range | None = None
        """설정하면 몇 번째 송신(1부터)이 실패할지를 이 범위로 정한다."""

    def send(self, mac_address: str) -> bool:
        self.sends += 1
        self._mac.events.append(("wol", self._mac.clock.now.isoformat()))
        if self.failing_sends is not None:
            return self.sends not in self.failing_sends
        return not self.fails


def _verdict(market: str = "domestic", promoted: bool = True) -> PromotionVerdict:
    return PromotionVerdict(
        market=market,
        horizon=5,
        algorithm="xgboost",
        promoted=promoted,
        challenger_rank_ic=0.12,
        champion_rank_ic=0.10,
        challenger_trained_date=SATURDAY,
    )


def _key(verdict: PromotionVerdict) -> tuple[str, int, str]:
    return (verdict.market, verdict.horizon, verdict.algorithm)


class _FailingStore(RunRecordStore):
    def __init__(self) -> None:
        super().__init__(None)


class _SpyStore(RunRecordStore):
    """저장된 단계를 순서대로 남기고, `fail_from`번째 저장부터 실패한다."""

    def __init__(self, directory: Path, *, fail_from: int | None = None) -> None:
        super().__init__(directory)
        self.saved_phases: list[RunPhase] = []
        self._fail_from = fail_from

    def save(self, record: RunRecord) -> None:
        if self._fail_from is not None and len(self.saved_phases) + 1 >= self._fail_from:
            raise RunRecordStoreError("disk went read-only (fake)")
        self.saved_phases.append(record.phase)
        super().save(record)


@dataclass
class _Harness:
    coordinator: RecoveryCoordinator
    mac: _FakeMac
    clock: _Clock
    metrics: TrainingMetrics
    registry: CollectorRegistry
    store: RunRecordStore
    wol: _FakeWol
    spawned: list[Callable[[], None]]

    def counter(self, stage: str, outcome: str) -> float:
        value = self.registry.get_sample_value(
            TRAINING_RUN_TOTAL_NAME, {"stage": stage, "outcome": outcome}
        )
        return value or 0.0

    def failures(self) -> dict[str, float]:
        return self.outcomes("failure")

    def outcomes(self, outcome: str) -> dict[str, float]:
        """`outcome` 값별 `stage` → 카운터 값. 0인 표본은 뺀다."""
        result: dict[str, float] = {}
        for metric in self.registry.collect():
            for sample in metric.samples:
                if (
                    sample.name == TRAINING_RUN_TOTAL_NAME
                    and sample.labels["outcome"] == outcome
                    and sample.value
                ):
                    result[sample.labels["stage"]] = sample.value
        return result

    def record(self, run_id: str = RUN_ID) -> RunRecord:
        loaded = self.store.load(run_id)
        assert loaded is not None
        return loaded

    def run_spawned(self) -> None:
        for _ in range(_MAX_SPAWNED_RUNS):
            if not self.spawned:
                return
            self.spawned.pop(0)()
        raise _RunawayDriver(f"넘겨받은 구동이 {_MAX_SPAWNED_RUNS}회를 넘었습니다")


def _harness(
    tmp_path: Path,
    *,
    start: datetime = SUNDAY_FIRE,
    store: RunRecordStore | None = None,
    wol_fails: bool = False,
) -> _Harness:
    config = _config(tmp_path)
    if config.run_record_dir is not None:
        config.run_record_dir.mkdir(parents=True, exist_ok=True)
    clock = _Clock(start)
    mac = _FakeMac(clock=clock)
    registry = CollectorRegistry()
    metrics = TrainingMetrics(registry=registry)
    wol = _FakeWol(mac, fails=wol_fails)
    effective_store = store if store is not None else RunRecordStore(config.run_record_dir)
    spawned: list[Callable[[], None]] = []

    def gate_fn_factory(data_as_of: date, attempt_id: str):
        return build_gate_promotion_fn(
            config=config,
            metrics=metrics,
            data_as_of=data_as_of,
            attempt_id=attempt_id,
            connection_factory=mac.connection,
            timeout_seconds=GATE_TIMEOUT,
            sleep_fn=lambda _s: None,
            emit_failure_signal=False,
        )

    def weekly_attempt(
        run_id: str,
        data_as_of: date,
        attempt_number: int,
        listener: StageListener,
        promotion_gate_fn: PromotionGateFn,
    ) -> RunOutcome:
        return execute_scheduled_training_run(
            run_kind="weekly",
            run_id=run_id,
            market="all",
            horizon=0,
            algorithm="all",
            data_as_of=data_as_of,
            config=config,
            wol_sender=wol,
            connection_factory=mac.connection,
            metrics=metrics,
            sleep_fn=lambda _s: None,
            time_fn=clock.time,
            promotion_gate_fn=promotion_gate_fn,
            attempt_number=attempt_number,
            stage_listener=listener,
            emit_failure_signal=False,
        )

    def monthly_attempt(
        run_id: str, data_as_of: date, attempt_number: int, listener: StageListener
    ) -> None:
        execute_monthly_campaign_run(
            run_id=run_id,
            data_as_of=data_as_of,
            config=config,
            wol_sender=wol,
            connection_factory=mac.connection,
            metrics=metrics,
            combos=(),
            sleep_fn=lambda _s: None,
            time_fn=clock.time,
            attempt_number=attempt_number,
            stage_listener=listener,
            emit_failure_signal=False,
        )

    coordinator = RecoveryCoordinator(
        config=config,
        metrics=metrics,
        store=effective_store,
        wol_sender=wol,
        connection_factory=mac.connection,
        weekly_attempt_fn=weekly_attempt,
        monthly_attempt_fn=monthly_attempt,
        gate_fn_factory=gate_fn_factory,
        gate_timeout_seconds=GATE_TIMEOUT,
        time_fn=clock.time,
        sleep_fn=lambda _s: None,
        wait_fn=clock.wait,
        spawn_fn=spawned.append,
    )
    return _Harness(coordinator, mac, clock, metrics, registry, effective_store, wol, spawned)


def _fire_weekly(h: _Harness, run_id: str = RUN_ID) -> bool:
    return h.coordinator.fire(
        run_kind="weekly", run_id=run_id, data_as_of=SATURDAY, fired_at=h.clock.now
    )


def _seed(h: _Harness, **changes: object) -> RunRecord:
    base = RunRecord(
        run_id=RUN_ID,
        run_kind="weekly",
        data_as_of=SATURDAY,
        phase=RunPhase.REMOTE_RUNNING,
        attempt_count=1,
        remote_job=RemoteJob(kind="train", attempt_number=1, dispatched_at=SUNDAY_FIRE),
        next_attempt_at=None,
        deadline=compute_deadline("weekly", SUNDAY_FIRE.date()),
        recorded_success_combos=frozenset(),
        final_result=None,
    )
    record = replace(base, **changes)
    h.store.save(record)
    return record


def _resume(h: _Harness) -> None:
    h.coordinator.resume_pending()
    h.run_spawned()


def _remote_work(h: _Harness) -> list[str]:
    return [event[0] for event in h.mac.events if event[0] in {"train", "campaign", "gate"}]


class TestDeadline:
    def test_weekly_deadline_is_next_day_0900(self):
        assert compute_deadline("weekly", date(2026, 11, 29)) == datetime(
            2026, 11, 30, 9, 0, tzinfo=KST
        )

    def test_monthly_deadline_is_next_day_midnight(self):
        assert compute_deadline("monthly", date(2027, 2, 1)) == datetime(
            2027, 2, 2, 0, 0, tzinfo=KST
        )


class TestFirstAttempt:
    """정상 경로: 실행 기록을 남기며 첫 시도가 성공한다."""

    def test_success_records_every_stage_and_final_result(self, tmp_path: Path):
        store = _SpyStore(tmp_path / "run-records")
        h = _harness(tmp_path, store=store)

        assert _fire_weekly(h) is True

        record = h.record()
        assert record.final_result is FinalResult.SUCCEEDED
        assert record.attempt_count == 1
        assert store.saved_phases[:5] == [
            RunPhase.BLOCKED,
            RunPhase.DISPATCHING,
            RunPhase.REMOTE_RUNNING,
            RunPhase.PROMOTING,
            RunPhase.GATE_RUNNING,
        ]
        assert _remote_work(h) == ["train", "gate"]
        assert h.mac.count("promote") == 1
        assert h.counter("success", "success") == 1
        assert h.failures() == {}
        assert h.spawned == []

    def test_occupancy_probe_sends_wol_before_ssh(self, tmp_path: Path):
        h = _harness(tmp_path)

        _fire_weekly(h)

        names = [event[0] for event in h.mac.events]
        assert names[:3] == ["wol", "connect", "probe_any"]


class TestRunRecordUnavailable:
    """AC-ATR-003 (코디네이터 쪽): 기록을 만들 수 없으면 아무 조치 없이 False."""

    def test_fire_returns_false_and_notifies(self, tmp_path: Path):
        h = _harness(tmp_path, store=_FailingStore())

        assert _fire_weekly(h) is False

        assert _remote_work(h) == []
        assert h.counter("run_record", "failure") == 1

    def test_resume_with_unreadable_store_notifies_without_action(self, tmp_path: Path):
        h = _harness(tmp_path, store=_FailingStore())

        _resume(h)

        assert h.mac.events == []
        assert h.counter("run_record", "failure") == 1

    def test_unreadable_record_is_reported_and_left_alone(self, tmp_path: Path):
        h = _harness(tmp_path)
        _seed(h)
        assert h.store._directory is not None
        (h.store._directory / "brokenrun.json").write_text("{", encoding="utf-8")
        h.mac.completion[f"{RUN_ID}-a1"] = "0"

        _resume(h)

        assert h.counter("run_record", "failure") == 1
        assert h.record().final_result is FinalResult.SUCCEEDED

    def test_write_failure_mid_attempt_stops_after_first_attempt(self, tmp_path: Path):
        store = _SpyStore(tmp_path / "run-records", fail_from=3)
        h = _harness(tmp_path, store=store)
        h.mac.train_exit_codes = [1]

        _fire_weekly(h)
        h.run_spawned()

        assert _remote_work(h) == ["train"]
        assert h.counter("run_record", "failure") == 1


class TestRecoveryOnStartup:
    """AC-ATR-006/007/008/009 판정표(재시작 뒤)."""

    def test_success_with_staging_promotes_then_gates(self, tmp_path: Path):
        h = _harness(tmp_path)
        _seed(h)
        h.mac.completion[f"{RUN_ID}-a1"] = "0"
        h.mac.staging_present = True

        _resume(h)

        assert _remote_work(h) == ["gate"]
        assert h.mac.count("promote") == 1
        gate = next(e for e in h.mac.events if e[0] == "gate")
        assert gate[1] == f"{RUN_ID}-a1"
        assert gate[2] == "yes"
        assert h.record().final_result is FinalResult.SUCCEEDED
        assert h.record().attempt_count == 1
        assert h.counter("success", "success") == 1

    def test_success_without_staging_skips_promotion(self, tmp_path: Path):
        h = _harness(tmp_path)
        _seed(h)
        h.mac.completion[f"{RUN_ID}-a1"] = "0"
        h.mac.staging_present = False

        _resume(h)

        assert h.mac.count("promote") == 0
        assert _remote_work(h) == ["gate"]
        assert next(e for e in h.mac.events if e[0] == "gate")[2] == "yes"

    def test_promoting_phase_decides_by_staging(self, tmp_path: Path):
        h = _harness(tmp_path)
        _seed(h, phase=RunPhase.PROMOTING)
        h.mac.staging_present = True

        _resume(h)

        assert h.mac.count("promote") == 1
        assert _remote_work(h) == ["gate"]

    @pytest.mark.parametrize("phase", [RunPhase.REMOTE_RUNNING, RunPhase.PROMOTING])
    def test_post_success_check_failure_reruns_gate_only(self, tmp_path: Path, phase: RunPhase):
        """REQ-ATR-006/009: 회수 후처리의 원격 확인이 실패하면 학습이 아니라 게이트만
        다시 실행한다. 판정용 WoL은 통과하고 후처리용 WoL(재시도 3회)만 실패시킨다."""
        h = _harness(tmp_path)
        _seed(h, phase=phase)
        h.mac.completion[f"{RUN_ID}-a1"] = "0"
        h.mac.staging_present = True
        # REMOTE_RUNNING은 판정(1회) 뒤 후처리, PROMOTING은 바로 후처리다.
        first_post_send = 2 if phase is RunPhase.REMOTE_RUNNING else 1
        h.wol.failing_sends = range(first_post_send, first_post_send + 3)

        _resume(h)

        assert "train" not in _remote_work(h)
        assert _remote_work(h) == ["gate"]
        assert h.mac.count("promote") == 1
        assert h.record().attempt_count == 2  # OD-8: 게이트만 재실행해도 1회
        assert h.outcomes("retry_scheduled") == {"promotion_gate": 1.0}
        assert h.record().final_result is FinalResult.SUCCEEDED

    def test_unmounted_share_is_not_read_as_missing_completion_record(self, tmp_path: Path):
        """REQ-ATR-004/006: 공유가 풀려 완료 기록을 읽지 못하면 "기록 없음 = 사망"이 아니라
        확인 실패다. 재학습하지 않고 재확인하며, 공유가 돌아오면 재학습 없이 회수한다."""
        h = _harness(tmp_path)
        _seed(h)
        h.mac.completion[f"{RUN_ID}-a1"] = "0"
        h.mac.staging_present = True
        h.mac.mount_lost = True

        def _remount() -> None:
            h.mac.mount_lost = False

        h.clock.hooks.append((SUNDAY_FIRE + timedelta(hours=1), _remount))

        _resume(h)

        assert _remote_work(h) == ["gate"]
        assert h.mac.count("promote") == 1
        assert h.record().attempt_count == 1
        assert h.record().final_result is FinalResult.SUCCEEDED
        assert h.outcomes("retry_scheduled") == {}

    def test_persistently_unmounted_share_ends_at_the_attempts_timeout(self, tmp_path: Path):
        """마운트가 끝내 돌아오지 않으면 그 시도의 원격 타임아웃(주간 4시간)에서
        `gave_up_timeout`으로 끝나고 `timeout` 최종 실패를 1회 남긴다(REQ-ATR-007/011)."""
        h = _harness(tmp_path)
        _seed(h)
        h.mac.completion[f"{RUN_ID}-a1"] = "0"
        h.mac.mount_lost = True

        _resume(h)

        assert _remote_work(h) == []
        assert h.record().attempt_count == 1
        assert h.record().final_result is FinalResult.GAVE_UP_TIMEOUT
        assert h.failures() == {"timeout": 1.0}
        assert h.outcomes("retry_scheduled") == {}
        assert h.clock.now == SUNDAY_FIRE + timedelta(hours=4)

    @pytest.mark.parametrize("phase", [RunPhase.REMOTE_RUNNING, RunPhase.PROMOTING])
    def test_unmounted_share_is_a_failed_check_not_promotion_done(
        self, tmp_path: Path, phase: RunPhase
    ):
        """design.md §3 승격 완료 판정: 공유를 확인하지 못하면 "스테이징 없음 = 승격
        완료"로 보지 않는다. 게이트를 돌리지 않고 확인 실패로 재시도하다 횟수를 쓴다."""
        h = _harness(tmp_path)
        _seed(h, phase=phase)
        h.mac.completion[f"{RUN_ID}-a1"] = "0"
        h.mac.staging_present = True
        if phase is RunPhase.PROMOTING:
            h.mac.mount_lost = True  # 완료 기록을 읽지 않고 바로 스테이징을 본다
        else:
            # 판정 세션에서 완료 기록을 읽은 뒤, 후처리 세션 전에 공유가 풀린다.
            def _lose_mount() -> None:
                h.mac.mount_lost = True

            h.mac.on_completion_read = _lose_mount

        _resume(h)

        assert _remote_work(h) == []
        assert h.mac.count("promote") == 0
        assert h.record().final_result is FinalResult.GAVE_UP_EXHAUSTED
        assert h.outcomes("retry_scheduled") == {"promotion_gate": 3.0}
        assert h.failures() == {"promotion_gate": 1.0}
        assert h.counter("success", "success") == 0

    def test_monthly_success_runs_post_processing_only(self, tmp_path: Path):
        h = _harness(tmp_path, start=datetime(2027, 2, 1, 9, 0, tzinfo=KST))
        _seed(
            h,
            run_id=MONTHLY_RUN_ID,
            run_kind="monthly",
            remote_job=RemoteJob(
                kind="campaign",
                attempt_number=1,
                dispatched_at=datetime(2027, 2, 1, 6, 0, tzinfo=KST),
            ),
            deadline=compute_deadline("monthly", date(2027, 2, 1)),
        )
        h.mac.completion[f"{MONTHLY_RUN_ID}-a1"] = "0"

        _resume(h)

        assert _remote_work(h) == []
        assert h.counter("success", "success") == 1
        assert h.record(MONTHLY_RUN_ID).final_result is FinalResult.SUCCEEDED

    def test_monthly_post_processing_phase_resumes(self, tmp_path: Path):
        h = _harness(tmp_path, start=datetime(2027, 2, 3, 9, 0, tzinfo=KST))
        _seed(
            h,
            run_id=MONTHLY_RUN_ID,
            run_kind="monthly",
            phase=RunPhase.POST_PROCESSING,
            deadline=compute_deadline("monthly", date(2027, 2, 1)),
        )

        _resume(h)

        # OD-23: 월간 회수는 마감(2일 00:00) 뒤에도 한다.
        assert h.counter("success", "success") == 1
        assert h.mac.events == []

    @pytest.mark.parametrize("completion", ["1", None], ids=["failed", "dead"])
    def test_failed_or_dead_attempt_schedules_retry(self, tmp_path: Path, completion: str | None):
        h = _harness(tmp_path, start=SUNDAY_FIRE + timedelta(hours=1))
        _seed(h)
        if completion is not None:
            h.mac.completion[f"{RUN_ID}-a1"] = completion
        confirmed_at = h.clock.now

        _resume(h)

        assert h.mac.times("train") == [confirmed_at + RETRY_INTERVAL]
        assert [e[1] for e in h.mac.events if e[0] == "train"] == [f"{RUN_ID}-a2"]
        assert h.record().attempt_count == 2
        assert h.record().final_result is FinalResult.SUCCEEDED
        assert h.failures() == {}

    def test_running_attempt_waits_then_recovers(self, tmp_path: Path):
        h = _harness(tmp_path, start=SUNDAY_FIRE + timedelta(hours=1))
        _seed(h)
        attempt = f"{RUN_ID}-a1"
        h.mac.alive_attempts.add(attempt)

        def _finish_remote() -> None:
            h.mac.alive_attempts.discard(attempt)
            h.mac.completion[attempt] = "0"
            h.mac.staging_present = True

        h.clock.hooks.append((SUNDAY_FIRE + timedelta(hours=2), _finish_remote))

        _resume(h)

        assert _remote_work(h) == ["gate"]  # 대기 중 새 디스패치 0회
        assert h.mac.count("promote") == 1
        assert h.record().final_result is FinalResult.SUCCEEDED

    def test_wait_limit_uses_this_attempts_dispatch_time(self, tmp_path: Path):
        """AC-ATR-007 (b): 재시도 2회째 대기 상한은 그 재시도의 디스패치 시작 기준."""
        retry_started = SUNDAY_FIRE + timedelta(hours=3)
        h = _harness(tmp_path, start=retry_started + timedelta(hours=1))
        _seed(
            h,
            attempt_count=2,
            remote_job=RemoteJob(kind="train", attempt_number=2, dispatched_at=retry_started),
        )
        h.mac.alive_attempts.add(f"{RUN_ID}-a2")

        _resume(h)

        record = h.record()
        assert record.final_result is FinalResult.GAVE_UP_TIMEOUT
        assert h.clock.now == retry_started + timedelta(hours=4)
        assert h.counter("timeout", "failure") == 1
        assert _remote_work(h) == []

    def test_gate_running_waits_then_reruns_gate_only(self, tmp_path: Path):
        """AC-ATR-007 (c) / AC-ATR-009 (b)."""
        gate_started = SUNDAY_FIRE + timedelta(hours=3)
        h = _harness(tmp_path, start=gate_started + timedelta(minutes=10))
        _seed(
            h,
            phase=RunPhase.GATE_RUNNING,
            remote_job=RemoteJob(kind="gate", attempt_number=1, dispatched_at=gate_started),
        )
        h.mac.alive_attempts.add(f"{RUN_ID}-a1")
        h.clock.hooks.append(
            (gate_started + timedelta(minutes=40), lambda: h.mac.alive_attempts.clear())
        )

        _resume(h)

        assert _remote_work(h) == ["gate"]
        gate = next(e for e in h.mac.events if e[0] == "gate")
        assert gate[1] == f"{RUN_ID}-a2"
        assert h.mac.count("promote") == 0
        record = h.record()
        assert record.final_result is FinalResult.SUCCEEDED
        assert record.attempt_count == 2

    def test_gate_running_past_limit_times_out(self, tmp_path: Path):
        gate_started = SUNDAY_FIRE + timedelta(hours=3)
        h = _harness(tmp_path, start=gate_started + timedelta(minutes=10))
        _seed(
            h,
            phase=RunPhase.GATE_RUNNING,
            remote_job=RemoteJob(kind="gate", attempt_number=1, dispatched_at=gate_started),
        )
        h.mac.alive_attempts.add(f"{RUN_ID}-a1")

        _resume(h)

        assert h.record().final_result is FinalResult.GAVE_UP_TIMEOUT
        assert h.clock.now == gate_started + timedelta(seconds=GATE_TIMEOUT)
        assert _remote_work(h) == []

    def test_retry_pending_due_in_past_starts_immediately(self, tmp_path: Path):
        """AC-ATR-016 (b)."""
        h = _harness(tmp_path, start=datetime(2026, 11, 30, 8, 20, tzinfo=KST))
        _seed(
            h,
            phase=RunPhase.RETRY_PENDING,
            attempt_count=2,
            remote_job=RemoteJob(kind="train", attempt_number=2, dispatched_at=SUNDAY_FIRE),
            next_attempt_at=datetime(2026, 11, 30, 8, 10, tzinfo=KST),
        )

        _resume(h)

        assert h.mac.times("train") == [datetime(2026, 11, 30, 8, 20, tzinfo=KST)]
        assert h.mac.events[[e[0] for e in h.mac.events].index("train")][1] == f"{RUN_ID}-a3"
        assert h.record().attempt_count == 3

    def test_retry_pending_due_in_future_waits(self, tmp_path: Path):
        """AC-ATR-016 (a)."""
        h = _harness(tmp_path, start=datetime(2026, 11, 30, 8, 5, tzinfo=KST))
        _seed(
            h,
            phase=RunPhase.RETRY_PENDING,
            attempt_count=2,
            remote_job=RemoteJob(kind="train", attempt_number=2, dispatched_at=SUNDAY_FIRE),
            next_attempt_at=datetime(2026, 11, 30, 8, 10, tzinfo=KST),
        )

        _resume(h)

        assert h.mac.times("train") == [datetime(2026, 11, 30, 8, 10, tzinfo=KST)]
        assert h.record().attempt_count == 3


class TestSessionFailures:
    """AC-ATR-008 (c), AC-ATR-009 (a), AC-ATR-010, AC-ATR-011."""

    def test_exit_code_one_in_session_schedules_retry(self, tmp_path: Path):
        h = _harness(tmp_path)
        h.mac.train_exit_codes = [1]

        _fire_weekly(h)

        record = h.record()
        assert record.phase is RunPhase.RETRY_PENDING
        assert record.next_attempt_at == SUNDAY_FIRE + RETRY_INTERVAL
        assert len(h.spawned) == 1  # 대기는 데몬 스레드로 넘겼다

    def test_gate_exit_one_reruns_gate_only(self, tmp_path: Path):
        h = _harness(tmp_path)
        h.mac.gate_results = [CommandResult(exit_code=1)]

        _fire_weekly(h)
        h.run_spawned()

        assert _remote_work(h) == ["train", "gate", "gate"]
        gates = [e for e in h.mac.events if e[0] == "gate"]
        assert gates[1][1] == f"{RUN_ID}-a2"
        assert h.mac.count("promote") == 1
        assert h.mac.times("gate")[1] == SUNDAY_FIRE + RETRY_INTERVAL
        assert h.record().final_result is FinalResult.SUCCEEDED
        assert h.record().attempt_count == 2

    @pytest.mark.parametrize(
        "case",
        ["dispatch", "gate_rerun", "restart_check", "occupancy_check"],
    )
    def test_ssh_failure_after_wol_gives_up(self, tmp_path: Path, case: str):
        h = _harness(tmp_path)
        if case == "dispatch":
            h.mac.connect_ok_count = 1  # 점유 확인은 붙고, 학습 디스패치 연결부터 실패
            _fire_weekly(h)
        elif case == "gate_rerun":
            _seed(
                h,
                phase=RunPhase.GATE_RETRY_PENDING,
                remote_job=RemoteJob(kind="gate", attempt_number=1, dispatched_at=SUNDAY_FIRE),
                next_attempt_at=SUNDAY_FIRE,
            )
            h.mac.connect_fails = True
            _resume(h)
        elif case == "restart_check":
            _seed(h)
            h.mac.connect_fails = True
            _resume(h)
        else:
            _seed(h, phase=RunPhase.BLOCKED, attempt_count=0, remote_job=None)
            h.mac.connect_fails = True
            _resume(h)

        names = [event[0] for event in h.mac.events]
        assert names.index("wol") < names.index("connect")
        assert _remote_work(h) == []
        assert h.record().final_result is FinalResult.GAVE_UP_SSH
        assert h.counter("ssh", "failure") == 1
        assert h.spawned == []

    def test_training_timeout_gives_up_without_retry(self, tmp_path: Path):
        h = _harness(tmp_path)
        h.mac.train_timed_out = True

        _fire_weekly(h)
        h.run_spawned()

        assert h.record().final_result is FinalResult.GAVE_UP_TIMEOUT
        assert h.counter("timeout", "failure") == 1
        assert _remote_work(h) == ["train"]

    def test_gate_timeout_gives_up_without_retry(self, tmp_path: Path):
        h = _harness(tmp_path)
        h.mac.gate_results = [CommandResult(exit_code=-1, timed_out=True)]

        _fire_weekly(h)
        h.run_spawned()

        assert h.record().final_result is FinalResult.GAVE_UP_TIMEOUT
        assert _remote_work(h) == ["train", "gate"]


class TestRetryPolicy:
    """AC-ATR-012/013/014/015."""

    def test_weekly_always_failing_dispatches_four_times_15_minutes_apart(self, tmp_path: Path):
        h = _harness(tmp_path)
        h.mac.train_exit_codes = [1, 1, 1, 1]

        _fire_weekly(h)
        h.run_spawned()

        times = h.mac.times("train")
        assert len(times) == MAX_ATTEMPTS
        assert [b - a for a, b in zip(times, times[1:], strict=False)] == [RETRY_INTERVAL] * 3
        assert [e[1] for e in h.mac.events if e[0] == "train"] == [
            f"{RUN_ID}-a{n}" for n in range(1, 5)
        ]
        assert h.record().final_result is FinalResult.GAVE_UP_EXHAUSTED

    def test_gate_rerun_counts_toward_the_four(self, tmp_path: Path):
        h = _harness(tmp_path)
        h.mac.train_exit_codes = [1, 0]
        h.mac.gate_results = [CommandResult(exit_code=1), CommandResult(exit_code=1)]

        _fire_weekly(h)
        h.run_spawned()

        assert _remote_work(h) == ["train", "train", "gate", "gate", "gate"]
        assert h.record().final_result is FinalResult.SUCCEEDED
        assert h.record().attempt_count == MAX_ATTEMPTS

    def test_retry_keeps_original_data_as_of(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        h = _harness(tmp_path, start=datetime(2026, 11, 29, 23, 50, tzinfo=KST))
        h.mac.train_exit_codes = [1]
        commands: list[str] = []
        original = _FakeConnection.exec_command

        def _capture(
            self: _FakeConnection,
            command: str,
            timeout_seconds: float,
            *,
            on_output_line: Callable[[str], None] | None = None,
        ) -> CommandResult:
            commands.append(command)
            return original(self, command, timeout_seconds, on_output_line=on_output_line)

        monkeypatch.setattr(_FakeConnection, "exec_command", _capture)
        _fire_weekly(h)
        h.run_spawned()

        remote = [c for c in commands if "-m analyzer.training." in c]
        assert len(remote) == 3  # 학습, 재시도 학습(자정 뒤), 게이트
        assert all("--data-as-of 2026-11-28" in c for c in remote)

    @pytest.mark.parametrize(
        ("due", "starts"),
        [((8, 59, 59), True), ((9, 0, 0), False), ((9, 1, 0), False)],
        ids=["08:59:59", "09:00:00", "09:01"],
    )
    def test_weekly_deadline_boundary(
        self, tmp_path: Path, due: tuple[int, int, int], starts: bool
    ):
        due_at = datetime(2026, 11, 30, *due, tzinfo=KST)
        h = _harness(tmp_path, start=due_at - timedelta(minutes=1))
        _seed(
            h,
            phase=RunPhase.RETRY_PENDING,
            attempt_count=1,
            next_attempt_at=due_at,
        )

        _resume(h)

        assert (h.mac.count("train") == 1) is starts
        if not starts:
            assert h.record().final_result is FinalResult.GAVE_UP_DEADLINE
            assert h.counter("retry_deadline", "failure") == 1
            assert h.mac.events == []

    def test_weekly_recovery_not_started_after_deadline(self, tmp_path: Path):
        h = _harness(tmp_path, start=datetime(2026, 11, 30, 9, 0, tzinfo=KST))
        _seed(h)
        h.mac.completion[f"{RUN_ID}-a1"] = "0"

        _resume(h)

        assert _remote_work(h) == []
        assert h.mac.count("promote") == 0
        assert h.record().final_result is FinalResult.GAVE_UP_DEADLINE
        assert h.counter("retry_deadline", "failure") == 1

    @pytest.mark.parametrize(
        ("due", "starts"),
        [
            (datetime(2027, 2, 1, 23, 59, 59, tzinfo=KST), True),
            (datetime(2027, 2, 2, tzinfo=KST), False),
        ],
        ids=["23:59:59", "00:00:00"],
    )
    def test_monthly_deadline_boundary(self, tmp_path: Path, due: datetime, starts: bool):
        h = _harness(tmp_path, start=due - timedelta(minutes=1))
        _seed(
            h,
            run_id=MONTHLY_RUN_ID,
            run_kind="monthly",
            phase=RunPhase.RETRY_PENDING,
            remote_job=RemoteJob(
                kind="campaign",
                attempt_number=1,
                dispatched_at=datetime(2027, 2, 1, 6, 0, tzinfo=KST),
            ),
            next_attempt_at=due,
            deadline=compute_deadline("monthly", date(2027, 2, 1)),
        )

        _resume(h)

        assert (h.mac.count("campaign") == 1) is starts
        if not starts:
            assert h.counter("retry_deadline", "failure") == 1

    def test_monthly_always_failing_retries_three_times(self, tmp_path: Path):
        fire = datetime(2027, 2, 1, 6, 0, tzinfo=KST)
        h = _harness(tmp_path, start=fire)
        h.mac.campaign_exit_codes = [1, 1, 1, 1]

        h.coordinator.fire(
            run_kind="monthly", run_id=MONTHLY_RUN_ID, data_as_of=date(2027, 1, 31), fired_at=fire
        )
        h.run_spawned()

        times = h.mac.times("campaign")
        assert len(times) == MAX_ATTEMPTS
        assert [b - a for a, b in zip(times, times[1:], strict=False)] == [RETRY_INTERVAL] * 3
        assert h.record(MONTHLY_RUN_ID).final_result is FinalResult.GAVE_UP_EXHAUSTED


class TestConcurrency:
    """AC-ATR-020 (M6)."""

    @pytest.mark.parametrize(
        "running",
        [
            "/bin/bash -c 'TRAIN_ATTEMPT_ID=otherrun-a1 python -m analyzer.training.train'",
            "/bin/bash -c 'TRAIN_ATTEMPT_ID=monthly-a1 python -m analyzer.training.campaign'",
            "zsh -c 'TRAIN_ATTEMPT_ID=otherrun-a2 python -m analyzer.training.gate'",
            "python -m analyzer.training.train --data-as-of 2026-11-21",
        ],
        ids=["weekly", "campaign", "gate", "previous_lifetime"],
    )
    def test_remote_job_running_blocks_without_using_attempts(self, tmp_path: Path, running: str):
        h = _harness(tmp_path)
        h.mac.running_commands.append(running)

        _fire_weekly(h)

        record = h.record()
        assert _remote_work(h) == []
        assert record.phase is RunPhase.BLOCKED
        assert record.attempt_count == 0
        assert record.next_attempt_at == SUNDAY_FIRE + RETRY_INTERVAL

    def test_chain_occupier_blocks_before_remote_check(self, tmp_path: Path):
        """design.md §6: 승격 복사 단계(원격 판별에 보이지 않음)도 다른 실행을 막는다."""
        h = _harness(tmp_path)
        _seed(h, run_id="otherrun", phase=RunPhase.PROMOTING)

        _fire_weekly(h)

        assert h.mac.events == []
        assert h.record().phase is RunPhase.BLOCKED
        assert h.record().attempt_count == 0

    def test_monthly_waits_for_weekly_chain_on_sunday_the_first(self, tmp_path: Path):
        """AC-ATR-020 (e): 주간 사슬이 07:30에 끝나면 월간은 다음 재확인 시각에 시작한다."""
        fire = datetime(2026, 11, 1, 6, 0, tzinfo=KST)
        h = _harness(tmp_path, start=fire)
        weekly = _seed(
            h,
            phase=RunPhase.REMOTE_RUNNING,
            deadline=compute_deadline("weekly", date(2026, 11, 1)),
        )

        def _weekly_trains() -> bool:
            return h.clock.now < datetime(2026, 11, 1, 7, 0, tzinfo=KST)

        h.mac.any_job_alive = _weekly_trains
        h.clock.hooks.append(
            (
                datetime(2026, 11, 1, 7, 0, tzinfo=KST),
                lambda: h.store.save(replace(weekly, phase=RunPhase.PROMOTING)),
            )
        )
        h.clock.hooks.append(
            (
                datetime(2026, 11, 1, 7, 15, tzinfo=KST),
                lambda: h.store.save(replace(weekly, phase=RunPhase.GATE_RUNNING)),
            )
        )
        h.clock.hooks.append(
            (
                datetime(2026, 11, 1, 7, 30, tzinfo=KST),
                lambda: h.store.save(replace(weekly, final_result=FinalResult.SUCCEEDED)),
            )
        )

        h.coordinator.fire(
            run_kind="monthly", run_id=MONTHLY_RUN_ID, data_as_of=date(2026, 10, 31), fired_at=fire
        )
        assert h.record(MONTHLY_RUN_ID).attempt_count == 0
        h.run_spawned()

        assert h.mac.times("campaign") == [datetime(2026, 11, 1, 7, 30, tzinfo=KST)]
        assert h.record(MONTHLY_RUN_ID).attempt_count == 1
        assert h.record(MONTHLY_RUN_ID).final_result is FinalResult.SUCCEEDED

    def test_blocked_until_deadline_gives_up_with_blocked_deadline(self, tmp_path: Path):
        """AC-ATR-020 (f)."""
        fire = datetime(2027, 2, 1, 6, 0, tzinfo=KST)
        h = _harness(tmp_path, start=fire)
        h.mac.any_job_alive = lambda: True

        h.coordinator.fire(
            run_kind="monthly", run_id=MONTHLY_RUN_ID, data_as_of=date(2027, 1, 31), fired_at=fire
        )
        h.run_spawned()

        record = h.record(MONTHLY_RUN_ID)
        assert record.final_result is FinalResult.GAVE_UP_DEADLINE
        assert record.attempt_count == 0
        assert h.counter("blocked_deadline", "failure") == 1
        assert h.failures() == {"blocked_deadline": 1.0}
        assert h.clock.now == datetime(2027, 2, 2, 0, 0, tzinfo=KST)

    def test_blocked_restart_after_blocker_ended_dispatches_with_zero_attempts(
        self, tmp_path: Path
    ):
        """AC-ATR-020 (g)."""
        h = _harness(tmp_path, start=SUNDAY_FIRE + timedelta(minutes=20))
        _seed(
            h,
            phase=RunPhase.BLOCKED,
            attempt_count=0,
            remote_job=None,
            next_attempt_at=SUNDAY_FIRE + timedelta(minutes=15),
        )

        _resume(h)

        assert h.mac.count("probe_attempt") == 0  # 사망 판정을 하지 않았다
        assert [e[1] for e in h.mac.events if e[0] == "train"] == [f"{RUN_ID}-a1"]
        assert h.record().final_result is FinalResult.SUCCEEDED

    def test_wol_failure_during_occupancy_check_counts_as_an_attempt(self, tmp_path: Path):
        """OD-11: 동시 실행 확인의 WoL 송신 실패도 시도 1회로 세고 15분 뒤 재시도한다."""
        h = _harness(tmp_path)
        h.wol.failing_sends = range(1, 4)  # 첫 확인의 송신(재시도 3회)만 실패

        _fire_weekly(h)
        h.run_spawned()

        record = h.record()
        assert [e[1] for e in h.mac.events if e[0] == "train"] == [f"{RUN_ID}-a2"]
        assert h.mac.times("train") == [SUNDAY_FIRE + RETRY_INTERVAL]
        assert record.attempt_count == 2
        assert record.final_result is FinalResult.SUCCEEDED
        assert h.outcomes("retry_scheduled") == {"wol": 1.0}
        assert h.failures() == {}

    def test_persistent_wol_failure_during_occupancy_check_exhausts_attempts(self, tmp_path: Path):
        """OD-11: 송신 실패가 계속되면 마감까지 막혀 있지 않고 4회 뒤 `wol`로 끝난다."""
        h = _harness(tmp_path, wol_fails=True)

        _fire_weekly(h)
        h.run_spawned()

        record = h.record()
        assert _remote_work(h) == []
        assert record.attempt_count == MAX_ATTEMPTS
        assert record.final_result is FinalResult.GAVE_UP_EXHAUSTED
        assert h.outcomes("retry_scheduled") == {"wol": 3.0}
        assert h.failures() == {"wol": 1.0}
        assert h.clock.now == SUNDAY_FIRE + 3 * RETRY_INTERVAL


class TestGatePath:
    """AC-ATR-018: 주간 회수·재시도 경로는 매번 게이트를 거친다."""

    def test_retry_and_recovery_paths_run_the_gate(self, tmp_path: Path):
        h = _harness(tmp_path)
        h.mac.train_exit_codes = [1, 0]

        _fire_weekly(h)
        h.run_spawned()

        assert _remote_work(h) == ["train", "train", "gate"]
        assert h.record().final_result is FinalResult.SUCCEEDED

    def test_recovery_module_never_calls_manual_run(self):
        source = Path(__file__).parents[1] / "src/analyzer/orchestration/recovery.py"
        assert "manual_run" not in source.read_text(encoding="utf-8")


class TestLessCommonPaths:
    def _fire_monthly(self, h: _Harness) -> None:
        h.coordinator.fire(
            run_kind="monthly",
            run_id=MONTHLY_RUN_ID,
            data_as_of=date(2027, 1, 31),
            fired_at=h.clock.now,
        )
        h.run_spawned()

    def test_monthly_ssh_failure_in_session_gives_up(self, tmp_path: Path):
        h = _harness(tmp_path, start=datetime(2027, 2, 1, 6, 0, tzinfo=KST))
        h.mac.connect_ok_count = 1

        self._fire_monthly(h)

        assert h.record(MONTHLY_RUN_ID).final_result is FinalResult.GAVE_UP_SSH
        assert h.failures() == {"ssh": 1.0}  # design.md §12: SSH 최종 실패는 ssh 1회

    def test_monthly_timeout_in_session_gives_up(self, tmp_path: Path):
        h = _harness(tmp_path, start=datetime(2027, 2, 1, 6, 0, tzinfo=KST))
        h.mac.campaign_timed_out = True

        self._fire_monthly(h)

        assert h.record(MONTHLY_RUN_ID).final_result is FinalResult.GAVE_UP_TIMEOUT
        assert h.mac.count("campaign") == 1

    def test_monthly_retention_failure_still_succeeds(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        from analyzer.orchestration import monthly_dispatch

        def _boom(*_args: object) -> None:
            raise ValueError("retention integrity check failed (fake)")

        monkeypatch.setattr(monthly_dispatch, "apply_retention_for_combos", _boom)
        h = _harness(tmp_path, start=datetime(2027, 2, 1, 6, 0, tzinfo=KST))

        self._fire_monthly(h)

        assert h.record(MONTHLY_RUN_ID).final_result is FinalResult.SUCCEEDED
        assert h.mac.count("campaign") == 1

    def test_unexpected_attempt_error_falls_back_to_remote_check(self, tmp_path: Path):
        h = _harness(tmp_path)
        original = h.coordinator._weekly_attempt_fn
        raised = {"n": 0}

        def _flaky(
            run_id: str,
            data_as_of: date,
            attempt_number: int,
            listener: StageListener,
            gate_fn: PromotionGateFn,
        ) -> RunOutcome:
            if raised["n"] == 0:
                raised["n"] += 1
                listener(RunPhase.REMOTE_RUNNING, "train")
                raise OSError("channel closed (fake)")
            return original(run_id, data_as_of, attempt_number, listener, gate_fn)

        h.coordinator._weekly_attempt_fn = _flaky

        _fire_weekly(h)
        h.run_spawned()

        assert h.mac.count("probe_attempt") == 1  # 원격 확인으로 넘어갔다
        assert [e[1] for e in h.mac.events if e[0] == "train"] == [f"{RUN_ID}-a2"]
        assert h.record().final_result is FinalResult.SUCCEEDED

    def test_gate_ssh_failure_in_session_gives_up(self, tmp_path: Path):
        h = _harness(tmp_path)
        h.mac.connect_ok_count = 2  # 점유 확인, 학습은 붙고 게이트 연결부터 실패

        _fire_weekly(h)
        h.run_spawned()

        assert h.record().final_result is FinalResult.GAVE_UP_SSH
        assert _remote_work(h) == ["train"]

    def test_liveness_command_error_keeps_waiting_until_limit(self, tmp_path: Path):
        h = _harness(tmp_path, start=SUNDAY_FIRE + timedelta(hours=1))
        _seed(h)
        h.mac.attempt_probe_exit = 2

        _resume(h)

        assert h.record().final_result is FinalResult.GAVE_UP_TIMEOUT
        assert h.clock.now == SUNDAY_FIRE + timedelta(hours=4)
        assert _remote_work(h) == []

    def test_finished_records_are_not_resumed(self, tmp_path: Path):
        h = _harness(tmp_path)
        _seed(h, final_result=FinalResult.SUCCEEDED)

        _resume(h)

        assert h.mac.events == []

    def test_missing_completion_dir_treats_attempt_as_dead(self, tmp_path: Path):
        h = _harness(tmp_path, start=SUNDAY_FIRE + timedelta(hours=1))
        h.coordinator._config = replace(h.coordinator._config, completion_record_dir=None)
        _seed(h)

        _resume(h)

        assert h.mac.count("read_completion") == 0
        assert [e[1] for e in h.mac.events if e[0] == "train"] == [f"{RUN_ID}-a2"]


class TestStop:
    def test_stop_ends_waiting_driver(self, tmp_path: Path):
        h = _harness(tmp_path)
        coordinator = RecoveryCoordinator(
            config=_config(tmp_path),
            metrics=h.metrics,
            store=h.store,
            wol_sender=h.wol,
            connection_factory=h.mac.connection,
            weekly_attempt_fn=lambda *_a: RunOutcome(success=True),
            monthly_attempt_fn=lambda *_a: None,
            gate_fn_factory=lambda *_a: lambda _m: {},
            gate_timeout_seconds=GATE_TIMEOUT,
            time_fn=h.clock.time,
            sleep_fn=lambda _s: None,
            spawn_fn=h.spawned.append,
        )
        _seed(
            h,
            phase=RunPhase.RETRY_PENDING,
            next_attempt_at=SUNDAY_FIRE + timedelta(days=1),
        )
        coordinator.stop()

        coordinator.resume_pending()
        h.run_spawned()

        assert h.mac.events == []
        assert h.record().phase is RunPhase.RETRY_PENDING


class TestFailureSignals:
    """M5 — design.md §12: 재시도가 남은 실패는 `retry_scheduled`, 최종 실패는
    `failure` 정확히 1회(AC-ATR-008/010/011/012, REQ-ATR-023/024)."""

    def test_in_session_failure_is_intermediate(self, tmp_path: Path):
        """AC-ATR-008 (c)."""
        h = _harness(tmp_path)
        h.mac.train_exit_codes = [1]

        _fire_weekly(h)
        h.run_spawned()

        assert h.record().final_result is FinalResult.SUCCEEDED
        assert h.outcomes("retry_scheduled") == {"training": 1.0}
        assert h.failures() == {}

    @pytest.mark.parametrize("completion", ["1", None], ids=["failed", "dead"])
    def test_restart_failure_is_intermediate(self, tmp_path: Path, completion: str | None):
        """AC-ATR-008 (a)(b)."""
        h = _harness(tmp_path, start=SUNDAY_FIRE + timedelta(hours=1))
        _seed(h)
        if completion is not None:
            h.mac.completion[f"{RUN_ID}-a1"] = completion

        _resume(h)

        assert h.outcomes("retry_scheduled") == {"training": 1.0}
        assert h.failures() == {}

    def test_weekly_exhausted_three_intermediate_one_final(self, tmp_path: Path):
        """AC-ATR-012."""
        h = _harness(tmp_path)
        h.mac.train_exit_codes = [1, 1, 1, 1]

        _fire_weekly(h)
        h.run_spawned()

        assert h.outcomes("retry_scheduled") == {"training": 3.0}
        assert h.failures() == {"training": 1.0}

    def test_gate_failures_count_and_final_stage_is_the_last_failure(self, tmp_path: Path):
        """AC-ATR-012: 게이트만 실패한 시도를 섞어도 4회 안에 세고, 횟수 소진의 최종
        신호는 마지막 실패 단계값이다."""
        h = _harness(tmp_path)
        h.mac.train_exit_codes = [1, 0]
        h.mac.gate_results = [CommandResult(exit_code=1)] * 3

        _fire_weekly(h)
        h.run_spawned()

        assert _remote_work(h) == ["train", "train", "gate", "gate", "gate"]
        assert h.record().final_result is FinalResult.GAVE_UP_EXHAUSTED
        assert h.outcomes("retry_scheduled") == {"training": 1.0, "promotion_gate": 2.0}
        assert h.failures() == {"promotion_gate": 1.0}

    def test_wol_send_failure_in_session_is_intermediate(self, tmp_path: Path):
        """OD-11: WoL 송신 실패는 재시도 대상이다 — 중간 신호의 단계값은 `wol`."""
        h = _harness(tmp_path)
        h.coordinator._wol_sender = _FakeWol(h.mac)  # 점유 확인 WoL은 통과
        attempts = {"n": 0}
        original = h.coordinator._weekly_attempt_fn

        def _wol_fails_once(
            run_id: str,
            data_as_of: date,
            attempt_number: int,
            listener: StageListener,
            gate_fn: PromotionGateFn,
        ) -> RunOutcome:
            attempts["n"] += 1
            h.wol.fails = attempts["n"] == 1
            return original(run_id, data_as_of, attempt_number, listener, gate_fn)

        h.coordinator._weekly_attempt_fn = _wol_fails_once

        _fire_weekly(h)
        h.run_spawned()

        assert h.record().final_result is FinalResult.SUCCEEDED
        assert h.outcomes("retry_scheduled") == {"wol": 1.0}
        assert h.failures() == {}

    @pytest.mark.parametrize(
        "case", ["dispatch", "gate_in_session", "gate_rerun", "restart_check", "occupancy_check"]
    )
    def test_ssh_failure_is_one_ssh_final_signal(self, tmp_path: Path, case: str):
        """AC-ATR-010: 어느 단계의 SSH 실패든 최종 신호는 `ssh` 1회뿐이다."""
        h = _harness(tmp_path)
        if case == "dispatch":
            h.mac.connect_ok_count = 1
            _fire_weekly(h)
        elif case == "gate_in_session":
            h.mac.connect_ok_count = 2
            _fire_weekly(h)
        elif case == "gate_rerun":
            _seed(
                h,
                phase=RunPhase.GATE_RETRY_PENDING,
                remote_job=RemoteJob(kind="gate", attempt_number=1, dispatched_at=SUNDAY_FIRE),
                next_attempt_at=SUNDAY_FIRE,
            )
            h.mac.connect_fails = True
            _resume(h)
        elif case == "restart_check":
            _seed(h)
            h.mac.connect_fails = True
            _resume(h)
        else:
            _seed(h, phase=RunPhase.BLOCKED, attempt_count=0, remote_job=None)
            h.mac.connect_fails = True
            _resume(h)
        h.run_spawned()

        assert h.record().final_result is FinalResult.GAVE_UP_SSH
        assert h.failures() == {"ssh": 1.0}
        assert h.outcomes("retry_scheduled") == {}

    @pytest.mark.parametrize("job", ["train", "gate"])
    def test_timeout_is_one_timeout_final_signal(self, tmp_path: Path, job: str):
        """AC-ATR-011."""
        h = _harness(tmp_path)
        if job == "train":
            h.mac.train_timed_out = True
        else:
            h.mac.gate_results = [CommandResult(exit_code=-1, timed_out=True)]

        _fire_weekly(h)
        h.run_spawned()

        assert h.record().final_result is FinalResult.GAVE_UP_TIMEOUT
        assert h.failures() == {"timeout": 1.0}
        assert h.outcomes("retry_scheduled") == {}

    def test_monthly_exhausted_three_intermediate_one_final(self, tmp_path: Path):
        fire = datetime(2027, 2, 1, 6, 0, tzinfo=KST)
        h = _harness(tmp_path, start=fire)
        h.mac.campaign_exit_codes = [1, 1, 1, 1]

        h.coordinator.fire(
            run_kind="monthly", run_id=MONTHLY_RUN_ID, data_as_of=date(2027, 1, 31), fired_at=fire
        )
        h.run_spawned()

        assert h.outcomes("retry_scheduled") == {"monthly_tuning": 3.0}
        assert h.failures() == {"monthly_tuning": 1.0}

    def test_monthly_timeout_is_one_timeout_final_signal(self, tmp_path: Path):
        fire = datetime(2027, 2, 1, 6, 0, tzinfo=KST)
        h = _harness(tmp_path, start=fire)
        h.mac.campaign_timed_out = True

        h.coordinator.fire(
            run_kind="monthly", run_id=MONTHLY_RUN_ID, data_as_of=date(2027, 1, 31), fired_at=fire
        )
        h.run_spawned()

        assert h.failures() == {"timeout": 1.0}

    def test_deadline_after_intermediate_failure_is_the_final_signal(self, tmp_path: Path):
        """AC-ATR-014: 중간 실패 뒤 마감을 넘기면 최종 신호는 `retry_deadline` 1회다."""
        h = _harness(tmp_path, start=datetime(2026, 11, 30, 8, 50, tzinfo=KST))
        _seed(h, deadline=datetime(2026, 11, 30, 9, 0, tzinfo=KST))
        h.mac.completion[f"{RUN_ID}-a1"] = "1"

        _resume(h)

        assert h.outcomes("retry_scheduled") == {"training": 1.0}
        assert h.failures() == {"retry_deadline": 1.0}

    def test_store_failure_mid_run_makes_the_attempt_failure_final(self, tmp_path: Path):
        """REQ-ATR-003: 실행 기록을 못 쓰게 된 뒤의 실패는 더 이상 재시도되지 않으므로
        중간 신호가 아니라 최종 실패로 남는다."""
        store = _SpyStore(tmp_path / "run-records", fail_from=3)
        h = _harness(tmp_path, store=store)
        h.mac.train_exit_codes = [1]

        _fire_weekly(h)
        h.run_spawned()

        assert _remote_work(h) == ["train"]
        assert h.failures() == {"run_record": 1.0, "training": 1.0}
        assert h.outcomes("retry_scheduled") == {}


class TestRecoveredSignal:
    """M5 — design.md §12: 회수·재시도를 거친 최종 성공은 기존 성공 기록에 더해
    `stage="recovery", outcome="recovered"`를 정확히 1회 남긴다. 첫 시도 성공은 그대로다
    (AC-ATR-023/024)."""

    def _recovered(self, h: _Harness) -> float:
        return h.counter("recovery", "recovered")

    def test_first_attempt_success_is_unchanged(self, tmp_path: Path):
        h = _harness(tmp_path)

        _fire_weekly(h)

        assert self._recovered(h) == 0
        assert h.counter("success", "success") == 1

    def test_retry_success_is_recovered(self, tmp_path: Path):
        h = _harness(tmp_path)
        h.mac.train_exit_codes = [1, 0]

        _fire_weekly(h)
        h.run_spawned()

        assert self._recovered(h) == 1
        assert h.counter("success", "success") == 1

    def test_gate_only_rerun_success_is_recovered(self, tmp_path: Path):
        h = _harness(tmp_path)
        h.mac.gate_results = [CommandResult(exit_code=1)]

        _fire_weekly(h)
        h.run_spawned()

        assert self._recovered(h) == 1

    def test_restart_recovery_is_recovered(self, tmp_path: Path):
        h = _harness(tmp_path)
        _seed(h)
        h.mac.completion[f"{RUN_ID}-a1"] = "0"

        _resume(h)

        assert h.record().final_result is FinalResult.SUCCEEDED
        assert self._recovered(h) == 1

    def test_monthly_post_processing_recovery_is_recovered(self, tmp_path: Path):
        h = _harness(tmp_path, start=datetime(2027, 2, 1, 9, 0, tzinfo=KST))
        _seed(
            h,
            run_id=MONTHLY_RUN_ID,
            run_kind="monthly",
            phase=RunPhase.POST_PROCESSING,
            deadline=compute_deadline("monthly", date(2027, 2, 1)),
        )

        _resume(h)

        assert self._recovered(h) == 1

    @pytest.mark.parametrize("exit_codes", [[0], [1, 0]], ids=["first", "retry"])
    def test_monthly_success(self, tmp_path: Path, exit_codes: list[int]):
        fire = datetime(2027, 2, 1, 6, 0, tzinfo=KST)
        h = _harness(tmp_path, start=fire)
        h.mac.campaign_exit_codes = list(exit_codes)

        h.coordinator.fire(
            run_kind="monthly", run_id=MONTHLY_RUN_ID, data_as_of=date(2027, 1, 31), fired_at=fire
        )
        h.run_spawned()

        assert self._recovered(h) == (len(exit_codes) - 1)
        assert h.counter("success", "success") == 1

    def test_final_failure_is_not_recovered(self, tmp_path: Path):
        h = _harness(tmp_path)
        h.mac.train_exit_codes = [1, 1, 1, 1]

        _fire_weekly(h)
        h.run_spawned()

        assert self._recovered(h) == 0


class TestStructuredLogs:
    """AC-ATR-023 (analyzer 쪽): 회수·대기·게이트 재실행·재시도 시도·포기 로그마다 논리
    실행 식별자와 시도 번호가 JSON 필드로 남는다."""

    _EVENTS = {
        "recovery": "training run recovery start",
        "wait": "training run waiting for remote",
        "blocked": "training run blocked",
        "gate_rerun": "training run attempt dispatch kind=gate",
        "retry_scheduled": "training run retry scheduled",
        "retry_dispatch": "training run attempt dispatch kind=train",
        "give_up": "training run finished result=gave_up",
    }

    def _payloads(self, caplog: pytest.LogCaptureFixture) -> list[dict[str, object]]:
        formatter = JsonFormatter()
        return [
            json.loads(formatter.format(record))
            for record in caplog.records
            if record.name == "analyzer.orchestration.recovery"
        ]

    def _assert_fields(self, payloads: list[dict[str, object]], event: str, run_id: str) -> None:
        prefix = self._EVENTS[event]
        matching = [p for p in payloads if str(p["message"]).startswith(prefix)]
        assert matching, f"{event} 로그가 없습니다"
        for payload in matching:
            assert payload["run_id"] == run_id
            assert isinstance(payload["attempt"], int)

    def test_weekly_events_carry_run_and_attempt(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        caplog.set_level(logging.INFO, logger="analyzer.orchestration.recovery")
        gate_started = SUNDAY_FIRE + timedelta(hours=3)
        h = _harness(tmp_path, start=gate_started + timedelta(minutes=10))
        _seed(
            h,
            phase=RunPhase.GATE_RUNNING,
            remote_job=RemoteJob(kind="gate", attempt_number=1, dispatched_at=gate_started),
        )
        h.mac.alive_attempts.add(f"{RUN_ID}-a1")
        h.clock.hooks.append(
            (gate_started + timedelta(minutes=40), lambda: h.mac.alive_attempts.clear())
        )
        h.mac.gate_results = [CommandResult(exit_code=1)]
        h.mac.train_exit_codes = [1]

        _resume(h)

        payloads = self._payloads(caplog)
        for event in ("wait", "gate_rerun", "retry_scheduled"):
            self._assert_fields(payloads, event, RUN_ID)

    def test_restart_recovery_retry_and_give_up_carry_run_and_attempt(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        caplog.set_level(logging.INFO, logger="analyzer.orchestration.recovery")
        h = _harness(tmp_path, start=SUNDAY_FIRE + timedelta(hours=1))
        _seed(h)
        h.mac.completion[f"{RUN_ID}-a1"] = "1"
        h.mac.train_exit_codes = [1, 1, 1]

        _resume(h)

        payloads = self._payloads(caplog)
        for event in ("retry_scheduled", "retry_dispatch", "give_up"):
            self._assert_fields(payloads, event, RUN_ID)

    def test_monthly_recovery_and_blocked_carry_run_and_attempt(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ):
        caplog.set_level(logging.INFO, logger="analyzer.orchestration.recovery")
        h = _harness(tmp_path, start=datetime(2027, 2, 1, 9, 0, tzinfo=KST))
        _seed(
            h,
            run_id=MONTHLY_RUN_ID,
            run_kind="monthly",
            phase=RunPhase.POST_PROCESSING,
            deadline=compute_deadline("monthly", date(2027, 2, 1)),
        )
        _resume(h)
        h.mac.running_commands.append("python -m analyzer.training.train")
        _fire_weekly(h, run_id="otherweekly")

        payloads = self._payloads(caplog)
        self._assert_fields(payloads, "recovery", MONTHLY_RUN_ID)
        self._assert_fields(payloads, "blocked", "otherweekly")


_X = ("domestic", 20, "xgboost")
_Y = ("overseas", 20, "xgboost")
_MONTHLY_SENTINEL = ("all", 0, "all")


def _combo_verdict(
    combo: tuple[str, int, str], *, promoted: bool = True, already_promoted: bool = False
) -> PromotionVerdict:
    return PromotionVerdict(
        market=combo[0],
        horizon=combo[1],
        algorithm=combo[2],
        promoted=promoted,
        challenger_rank_ic=0.031 if already_promoted else 0.02,
        champion_rank_ic=0.012,
        challenger_trained_date=SATURDAY,
        already_promoted=already_promoted,
    )


class TestSuccessRecordedOnce:
    """M7 — REQ-ATR-021 / AC-ATR-021 (NAS 쪽): "이미 승격됨" 조합은 보류로 기록하지 않고,
    이 논리 실행에서 아직 성공을 기록하지 않았을 때만 성공을 1회 기록한다. 기록한 조합은
    실행 기록에 남아 재시작 뒤에도 다시 기록되지 않는다."""

    def _seed_gate_running(self, h: _Harness, recorded: frozenset[tuple[str, int, str]]) -> None:
        _seed(
            h,
            phase=RunPhase.GATE_RUNNING,
            remote_job=RemoteJob(kind="gate", attempt_number=1, dispatched_at=SUNDAY_FIRE),
            recorded_success_combos=recorded,
        )

    def _held_back(self, h: _Harness) -> float:
        return h.counter("success", "held-back")

    def _rank_ic(self, h: _Harness, combo: tuple[str, int, str]) -> float | None:
        return h.registry.get_sample_value(
            RANK_IC_NAME, {"market": combo[0], "horizon": str(combo[1]), "algorithm": combo[2]}
        )

    def test_already_promoted_combo_recorded_once_when_not_yet_recorded(self, tmp_path: Path):
        h = _harness(tmp_path, start=SUNDAY_FIRE + timedelta(hours=1))
        self._seed_gate_running(h, frozenset())
        h.mac.gate_results = [[_combo_verdict(_X, already_promoted=True), _combo_verdict(_Y)]]

        _resume(h)

        assert _remote_work(h) == ["gate"]
        assert h.counter("success", "success") == 2  # X(이미 승격됨) 1 + Y 1
        assert self._held_back(h) == 0
        assert self._rank_ic(h, _X) == 0.031  # promotion_basis 값
        assert h.record().recorded_success_combos == frozenset({_X, _Y})

    def test_already_recorded_combo_is_not_recorded_again(self, tmp_path: Path):
        """게이트를 한 번 더 실행해도 X의 성공 기록은 늘지 않는다."""
        h = _harness(tmp_path, start=SUNDAY_FIRE + timedelta(hours=1))
        self._seed_gate_running(h, frozenset({_X}))
        h.mac.gate_results = [[_combo_verdict(_X, already_promoted=True), _combo_verdict(_Y)]]

        _resume(h)

        assert h.counter("success", "success") == 1  # Y만
        assert self._held_back(h) == 0
        assert h.record().recorded_success_combos == frozenset({_X, _Y})

    def test_in_session_success_records_combos_before_finishing(self, tmp_path: Path):
        """재시작이 게이트 결과 기록과 최종 결과 저장 사이에 와도 다시 기록되지 않도록,
        성공을 기록한 조합(보류 제외)은 기록 직전에 실행 기록에 남는다."""
        store = _SpyStore(tmp_path / "run-records")
        h = _harness(tmp_path, store=store)
        h.mac.gate_results = [[_combo_verdict(_X), _combo_verdict(_Y, promoted=False)]]
        saved_combos: list[frozenset[tuple[str, int, str]]] = []
        original_save = store.save

        def _spy(record: RunRecord) -> None:
            saved_combos.append(record.recorded_success_combos)
            original_save(record)

        store.save = _spy

        _fire_weekly(h)

        record = h.record()
        assert record.recorded_success_combos == frozenset({_X})
        assert frozenset({_X}) in saved_combos[:-1]  # 최종 결과 저장보다 먼저 남았다
        assert h.counter("success", "success") == 1
        assert self._held_back(h) == 1

    def test_monthly_in_session_success_marks_the_run_sentinel(self, tmp_path: Path):
        fire = datetime(2027, 2, 1, 6, 0, tzinfo=KST)
        h = _harness(tmp_path, start=fire)

        h.coordinator.fire(
            run_kind="monthly", run_id=MONTHLY_RUN_ID, data_as_of=date(2027, 1, 31), fired_at=fire
        )

        assert h.record(MONTHLY_RUN_ID).recorded_success_combos == frozenset({_MONTHLY_SENTINEL})
        assert h.counter("success", "success") == 1

    @pytest.mark.parametrize(
        ("recorded", "expected_success"),
        [(frozenset({_MONTHLY_SENTINEL}), 0), (frozenset(), 1)],
        ids=["already_recorded", "not_yet_recorded"],
    )
    def test_monthly_restart_during_post_processing_records_success_once(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        recorded: frozenset[tuple[str, int, str]],
        expected_success: int,
    ):
        """plan.md §F M7 위험: 월간 후처리(보존 정책) 도중 재시작하면 성공 지표가 두 번
        기록되던 경로. 보존 정책은 다시 수행하되 성공 지표는 1회뿐이다."""
        from analyzer.orchestration import monthly_dispatch

        retention_calls: list[object] = []
        monkeypatch.setattr(
            monthly_dispatch,
            "apply_retention_for_combos",
            lambda *args: retention_calls.append(args),
        )
        h = _harness(tmp_path, start=datetime(2027, 2, 1, 9, 0, tzinfo=KST))
        _seed(
            h,
            run_id=MONTHLY_RUN_ID,
            run_kind="monthly",
            phase=RunPhase.POST_PROCESSING,
            deadline=compute_deadline("monthly", date(2027, 2, 1)),
            recorded_success_combos=recorded,
        )

        _resume(h)

        assert h.counter("success", "success") == expected_success
        assert len(retention_calls) == 1
        record = h.record(MONTHLY_RUN_ID)
        assert record.final_result is FinalResult.SUCCEEDED
        assert record.recorded_success_combos == frozenset({_MONTHLY_SENTINEL})
