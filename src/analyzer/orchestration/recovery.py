"""학습 논리 실행의 판정·대기·재시도 (SPEC-ANALYZER-TRAIN-RECOVERY-001 M2·M3·M6).

design.md §2 상태 기계와 §3 판정표를 실행한다. 한 논리 실행은 cron 발화(`fire()`)나
기동 시 재개(`start_resume()`)에서 시작해 최종 결과가 날 때까지 `_step()`을 반복한다.

- 발화의 첫 단계(동시 실행 확인 → 첫 시도)는 cron 스레드에서 그대로 돈다. 기다려야
  하는 순간(재시도 15분, 막힘 재확인, 원격 대기)이 오면 나머지는 데몬 스레드로 넘긴다.
  기다리는 스레드는 `stop()`이 세우는 이벤트로 깨어나 바로 끝나므로 종료를 막지 않는다.
- 기동 시 재개도 데몬 스레드에서 돈다(REQ-ATR-002: 기동·HTTP·컨슈머를 막지 않는다).
- 원격 확인은 항상 WoL → 대기 → SSH 순서다(REQ-ATR-010). WoL 뒤에도 SSH 재시도가
  소진되면 그 논리 실행은 `gave_up_ssh`로 끝난다.
- 시도 횟수는 디스패치할 때 센다(design.md §3). `blocked`에서 기다린 시간과 재시작은
  횟수에 들어가지 않는다(REQ-ATR-012/020).
- 실행 기록을 쓸 수 없으면 그 논리 실행에 자동 조치를 더 하지 않고
  `stage="run_record"` 실패를 남긴다(REQ-ATR-003). cron 발화의 첫 시도는 그래도 1회 돈다.
- 실패 신호는 이 모듈만 남긴다(design.md §12, REQ-ATR-023/024). 시도 함수와 게이트
  함수는 신호 없이 실패를 결과·예외로 돌려주고(`emit_failure_signal=False`), 여기서
  재시도가 남았으면 `retry_scheduled`, 최종이면 `failure`를 정확히 1회 기록한다.

정상 경로의 1차 판정 근거는 여전히 SSH 종료코드다. 완료 기록·생존 판별은 세션이
끊겼거나 재시작한 뒤 `_judge()`에서만 쓴다(spec.md §0.3).
"""

import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from datetime import time as clock_time
from zoneinfo import ZoneInfo

from analyzer.common.logging import get_logger
from analyzer.orchestration.config import AutomationConfig
from analyzer.orchestration.gate_adapter import (
    GatePromotionFailure,
    GateSshFailure,
    GateTimeoutFailure,
)
from analyzer.orchestration.metrics import TrainingMetrics
from analyzer.orchestration.monthly_dispatch import (
    MONTHLY_SUCCESS_COMBO,
    MonthlyCampaignRunError,
    record_monthly_success,
)
from analyzer.orchestration.promotion_gate import PromotionVerdict
from analyzer.orchestration.run_record import (
    FinalResult,
    RemoteJob,
    RemoteJobKind,
    RunKind,
    RunPhase,
    RunRecord,
    RunRecordStore,
    RunRecordStoreError,
    StageListener,
    make_attempt_id,
)
from analyzer.orchestration.runner import RunOutcome, record_gate_verdicts
from analyzer.orchestration.ssh_dispatch import (
    REMOTE_MOUNT_CHECK_FAILED_EXIT,
    SshConnection,
    build_any_remote_job_alive_command,
    build_attempt_alive_command,
    build_completion_record_read_command,
    build_staging_probe_command,
    completion_record_path,
    connect_with_retry,
    interpret_liveness_exit_code,
    parse_completion_record,
    promote_staging_to_active,
)
from analyzer.orchestration.wol import WolSender, send_with_retry
from analyzer.training.campaign import POINT_COMBOS

_logger = get_logger(__name__)

_KST = ZoneInfo("Asia/Seoul")

RETRY_INTERVAL = timedelta(minutes=15)
"""REQ-ATR-012: 재시도 간격(직전 실패 확인 시각 기준, OD-7). `blocked` 재확인(OD-20)과
원격 대기 중 재확인도 같은 간격을 쓴다."""

MAX_ATTEMPTS = 4
"""REQ-ATR-012 / OD-4: 원래 시도 1 + 재시도 3. 게이트만 재실행해도 1회로 센다(OD-8)."""

WEEKLY_DEADLINE_TIME = clock_time(9, 0)
"""REQ-ATR-014 / OD-2: 발화 다음 날(월요일) 09:00:00 KST 이상이면 새 조치를 시작하지 않는다."""

MONTHLY_DEADLINE_TIME = clock_time(0, 0)
"""REQ-ATR-015 / OD-3: 발화 다음 날(2일) 00:00:00 KST 이상이면 새 재시도를 시작하지 않는다."""

_PROBE_COMMAND_TIMEOUT_SECONDS = 60.0
"""원격 확인 명령(`pgrep`, `cat`, `test -d`) 하나의 상한. 짧은 명령이라 학습 타임아웃과
무관하게 둔다."""

_OCCUPYING_PHASES = frozenset(
    {RunPhase.DISPATCHING, RunPhase.REMOTE_RUNNING, RunPhase.PROMOTING, RunPhase.GATE_RUNNING}
)
"""design.md §6: 이 단계에 있는 논리 실행이 맥북을 점유한다. 승격 복사는 원격 판별에
보이지 않으므로 학습과 게이트 사이의 틈을 이 점유가 막는다."""

PromotionGateFn = Callable[[bool], Mapping[tuple[str, int, str], PromotionVerdict]]
WeeklyAttemptFn = Callable[[str, date, int, StageListener, PromotionGateFn], RunOutcome]
"""(run_id, data_as_of, 시도 번호, 단계 알림, 게이트 함수) → 주간 학습 → 승격 → 게이트 1회.
게이트 함수는 코디네이터가 넘긴다 — 성공 기록을 실행 기록에 남기기 위해서다(REQ-ATR-021)."""
MonthlyAttemptFn = Callable[[str, date, int, StageListener], None]
"""(run_id, data_as_of, 시도 번호, 단계 알림) → 월간 캠페인 1회. 실패는
`MonthlyCampaignRunError`로 알린다."""
GateFnFactory = Callable[[date, str], PromotionGateFn]
"""(data_as_of, 시도 식별자) → 게이트 함수. REQ-ATR-018: 주간 회수·재시도는 항상 이
게이트를 거친다."""


def compute_deadline(run_kind: RunKind, fire_date: date) -> datetime:
    """REQ-ATR-014/015: 자동 조치를 새로 시작할 수 있는 상한(이 시각 이상이면 시작 안 함)."""
    at = WEEKLY_DEADLINE_TIME if run_kind == "weekly" else MONTHLY_DEADLINE_TIME
    return datetime.combine(fire_date + timedelta(days=1), at, tzinfo=_KST)


class _SshUnavailable(Exception):
    """WoL을 보낸 뒤에도 SSH 연결 재시도가 소진됐다 — 맥북 부재(REQ-ATR-010)."""


class _ProbeFailed(Exception):
    """원격 확인을 끝내지 못했다(WoL 송신 실패, 판별 명령의 예상 밖 결과). 맥북 부재
    신호가 아니므로 다음 재확인 때 다시 본다."""


class _WolSendFailed(_ProbeFailed):
    """WoL 매직패킷 송신이 재시도 끝에 실패했다(NAS 쪽 UDP 송신 오류). OD-11에 따라
    디스패치 전 확인에서 나도 시도 1회로 센다."""


class _RemoteSession:
    """한 SSH 세션 안에서 수행하는 원격 확인(design.md §3·§5)."""

    def __init__(self, connection: SshConnection, config: AutomationConfig) -> None:
        self._connection = connection
        self._config = config

    def _run(self, command: str) -> tuple[int, list[str]]:
        lines: list[str] = []
        result = self._connection.exec_command(
            command, timeout_seconds=_PROBE_COMMAND_TIMEOUT_SECONDS, on_output_line=lines.append
        )
        if result.timed_out:
            raise _ProbeFailed(f"원격 확인 명령 타임아웃: {command}")
        return result.exit_code, lines

    def any_job_alive(self) -> bool:
        """REQ-ATR-005 (1): 종류·출처와 무관한 원격 학습·캠페인·게이트."""
        exit_code, _ = self._run(build_any_remote_job_alive_command())
        return interpret_liveness_exit_code(exit_code)

    def attempt_alive(self, attempt_id: str) -> bool:
        """REQ-ATR-005 (2): 이 시도의 원격 작업."""
        exit_code, _ = self._run(build_attempt_alive_command(attempt_id))
        return interpret_liveness_exit_code(exit_code)

    def completion_exit_code(self, attempt_id: str) -> int | None:
        """REQ-ATR-004 완료 기록. 없거나 읽을 수 없거나 형식이 다르면 `None`(기록 없음).
        SMB 마운트를 확인하지 못하면 "기록 없음"이 아니라 확인 실패다."""
        record_dir = self._config.completion_record_dir
        if record_dir is None:
            return None
        path = completion_record_path(record_dir, attempt_id)
        exit_code, lines = self._run(
            build_completion_record_read_command(
                mount_script_path=self._config.mount_script_path, record_path=path
            )
        )
        if exit_code == REMOTE_MOUNT_CHECK_FAILED_EXIT:
            raise _ProbeFailed("완료 기록을 읽기 전 마운트 확인이 실패했습니다")
        if exit_code != 0:
            return None
        return parse_completion_record("\n".join(lines))

    def staging_exists(self, run_id: str) -> bool:
        """design.md §3 승격 완료 판정: 논리 실행 스테이징 디렉터리가 남아 있는지.
        SMB 마운트를 확인하지 못하면 "없음"이 아니라 확인 실패다."""
        staging = self._config.staging_models_root / run_id
        exit_code, _ = self._run(
            build_staging_probe_command(
                mount_script_path=self._config.mount_script_path, staging_dir=staging
            )
        )
        if exit_code not in (0, 1):
            raise _ProbeFailed(f"스테이징 확인 명령이 종료코드 {exit_code}로 끝났습니다")
        return exit_code == 0

    def promote(self, run_id: str) -> bool:
        return promote_staging_to_active(
            self._connection,
            self._config.staging_models_root / run_id,
            self._config.active_models_root,
        )


@dataclass
class _Run:
    """구동 중인 논리 실행 1건. 한 시점에 한 스레드만 만진다."""

    record: RunRecord
    unrecorded: bool = False
    """실행 기록 쓰기·읽기에 실패했다 — 더 이상 자동 조치를 하지 않는다(REQ-ATR-003)."""
    first_attempt_pending: bool = False
    """cron 발화가 만든 실행이고 아직 첫 시도를 디스패치하지 않았다. 실행 기록이 깨져도
    첫 시도는 1회 돈다(REQ-ATR-003)."""


def _spawn_daemon(target: Callable[[], None]) -> None:
    threading.Thread(target=target, name="training-recovery", daemon=True).start()


# @MX:ANCHOR: [AUTO] RecoveryCoordinator — 주간·월간 cron 발화와 기동 시 재개가 모두 이
# 객체를 통과한다. 판정표(design.md §3)와 동시 실행 금지(§6)가 여기 한 곳에 있다.
# @MX:REASON: fan_in >= 3(api.main 주간 잡·월간 잡·기동 재개). 판정 순서를 바꾸면 횟수
# 계산과 마감 경계(AC-ATR-012/014/020)가 함께 바뀐다.
class RecoveryCoordinator:
    def __init__(
        self,
        *,
        config: AutomationConfig,
        metrics: TrainingMetrics,
        store: RunRecordStore,
        wol_sender: WolSender,
        connection_factory: Callable[[], SshConnection],
        weekly_attempt_fn: WeeklyAttemptFn,
        monthly_attempt_fn: MonthlyAttemptFn,
        gate_fn_factory: GateFnFactory,
        gate_timeout_seconds: float,
        time_fn: Callable[[], float] = time.time,
        sleep_fn: Callable[[float], None] = time.sleep,
        wait_fn: Callable[[float], bool] | None = None,
        spawn_fn: Callable[[Callable[[], None]], None] = _spawn_daemon,
        wol_wait_seconds: float = 30.0,
        wol_max_retries: int = 3,
        ssh_max_retries: int = 6,
        ssh_retry_interval_seconds: float = 10.0,
    ) -> None:
        self._config = config
        self._metrics = metrics
        self._store = store
        self._wol_sender = wol_sender
        self._connection_factory = connection_factory
        self._weekly_attempt_fn = weekly_attempt_fn
        self._monthly_attempt_fn = monthly_attempt_fn
        self._gate_fn_factory = gate_fn_factory
        self._gate_timeout_seconds = gate_timeout_seconds
        self._time_fn = time_fn
        self._sleep_fn = sleep_fn
        self._stop_event = threading.Event()
        self._wait_fn = wait_fn if wait_fn is not None else self._stop_event.wait
        self._spawn_fn = spawn_fn
        self._wol_wait_seconds = wol_wait_seconds
        self._wol_max_retries = wol_max_retries
        self._ssh_max_retries = ssh_max_retries
        self._ssh_retry_interval_seconds = ssh_retry_interval_seconds
        # design.md §6: 같은 프로세스 안에서 점유 확인과 디스패치 표시는 한 번에 하나씩.
        self._dispatch_lock = threading.Lock()

    # ------------------------------------------------------------------ 진입점

    def fire(self, *, run_kind: RunKind, run_id: str, data_as_of: date, fired_at: datetime) -> bool:
        """cron 발화. 실행 기록을 만들지 못하면 `False`를 돌려주고 아무것도 하지 않는다 —
        호출자가 이 SPEC 이전과 같은 첫 시도를 1회 수행한다(REQ-ATR-003).

        `True`면 첫 단계까지 이 스레드에서 진행하고, 기다릴 일이 남으면 나머지를 데몬
        스레드로 넘긴 뒤 돌아온다."""
        record = RunRecord(
            run_id=run_id,
            run_kind=run_kind,
            data_as_of=data_as_of,
            phase=RunPhase.BLOCKED,
            attempt_count=0,
            remote_job=None,
            next_attempt_at=None,
            deadline=compute_deadline(run_kind, fired_at.astimezone(_KST).date()),
            recorded_success_combos=frozenset(),
            final_result=None,
        )
        run = _Run(record=record, first_attempt_pending=True)
        if not self._save(run):
            return False
        _logger.info(
            "training run fired run_id=%s run_kind=%s data_as_of=%s deadline=%s",
            run_id,
            run_kind,
            data_as_of,
            record.deadline.isoformat(),
            extra={"run_id": run_id, "attempt": 0},
        )
        self._drive(run, wake_at=self._now(), hand_off_on_wait=True)
        return True

    def start_resume(self) -> None:
        """REQ-ATR-002: 최종 결과가 없는 실행 기록의 판정을 백그라운드에서 시작한다."""
        self._spawn_fn(self.resume_pending)

    def resume_pending(self) -> None:
        """기록마다 구동 스레드를 띄운다. 목록을 읽지 못한 경우와 읽지 못한 기록은 자동
        조치 없이 운영자에게 알린다(REQ-ATR-003)."""
        try:
            listing = self._store.list_records()
        except RunRecordStoreError:
            self._notify_store_failure(run_id=None)
            return
        for run_id in listing.unreadable:
            self._notify_store_failure(run_id=run_id)
        for record in listing.records:
            if record.is_finished:
                continue
            run = _Run(record=record)
            wake_at = record.next_attempt_at or self._now()
            _logger.info(
                "training run resume run_id=%s phase=%s attempt=%s",
                record.run_id,
                record.phase.value,
                record.attempt_count,
                extra={"run_id": record.run_id, "attempt": record.attempt_count},
            )
            self._spawn_fn(lambda run=run, wake_at=wake_at: self._drive_safely(run, wake_at))

    def stop(self) -> None:
        """기다리는 구동 스레드를 모두 깨워 끝낸다. 진행 중인 원격 명령은 기다리지 않는다."""
        self._stop_event.set()

    # ------------------------------------------------------------------ 구동 루프

    def _drive_safely(self, run: _Run, wake_at: datetime) -> None:
        try:
            self._drive(run, wake_at=wake_at, hand_off_on_wait=False)
        except Exception:
            _logger.error(
                "training run driver crashed run_id=%s",
                run.record.run_id,
                exc_info=True,
                extra={"run_id": run.record.run_id, "attempt": run.record.attempt_count},
            )

    def _drive(self, run: _Run, *, wake_at: datetime, hand_off_on_wait: bool) -> None:
        while self._may_act(run) and not run.record.is_finished:
            delay = (wake_at - self._now()).total_seconds()
            if delay > 0:
                if hand_off_on_wait:
                    self._spawn_fn(lambda pending=wake_at: self._drive_safely(run, pending))
                    return
                if self._wait_fn(delay):
                    return
            wake_at = self._step(run)

    def _may_act(self, run: _Run) -> bool:
        return not run.unrecorded or run.first_attempt_pending

    def _step(self, run: _Run) -> datetime:
        """design.md §3 판정표 한 행을 수행하고 다음에 깨어날 시각을 돌려준다."""
        phase = run.record.phase
        if phase in (RunPhase.RETRY_PENDING, RunPhase.GATE_RETRY_PENDING):
            return self._retry_due(run)
        if phase is RunPhase.BLOCKED:
            return self._blocked(run)
        if phase is RunPhase.POST_PROCESSING:
            return self._monthly_post_processing(run)
        return self._judge(run)

    # ------------------------------------------------------------------ 디스패치 전

    def _retry_due(self, run: _Run) -> datetime:
        """`retry_pending`/`gate_retry_pending`: 예정 시각이 되면 마감을 먼저 본다(NN3)."""
        now = self._now()
        if now >= run.record.deadline:
            return self._finish(run, FinalResult.GAVE_UP_DEADLINE, failure_stage="retry_deadline")
        self._update(run, phase=RunPhase.BLOCKED, next_attempt_at=None)
        return self._blocked(run)

    def _blocked(self, run: _Run) -> datetime:
        """REQ-ATR-020: NAS 쪽 사슬 점유 → 맥북 쪽 아무 작업 순으로 본다. 둘 다 아니면
        시도를 디스패치하고 이때 1회를 센다."""
        now = self._now()
        if now >= run.record.deadline:
            return self._finish(run, FinalResult.GAVE_UP_DEADLINE, failure_stage="blocked_deadline")
        with self._dispatch_lock:
            occupier = self._find_occupier(run)
            if occupier is not None:
                self._log(run, "training run blocked by chain occupier=%s", occupier)
                return self._recheck_blocked(run)
            if not self._may_act(run):
                return now
            try:
                busy = self._probe(lambda session: session.any_job_alive())
            except _SshUnavailable:
                return self._finish(run, FinalResult.GAVE_UP_SSH, failure_stage="ssh")
            except _WolSendFailed as exc:
                # OD-11: 디스패치 전 WoL 송신 실패도 시도 1회다. 횟수와 재시도 예약을 한
                # 번에 저장하고, 게이트만 재실행할 차례였다면 그 종류를 유지한다.
                self._log(run, "training run occupancy check wol failed error=%s", exc)
                run.record = replace(run.record, attempt_count=run.record.attempt_count + 1)
                run.first_attempt_pending = False
                return self._schedule_retry(
                    run,
                    gate_only=self._next_dispatch_is_gate_only(run.record),
                    failed_stage="wol",
                )
            except _ProbeFailed as exc:
                self._log(run, "training run occupancy check failed error=%s", exc)
                return self._recheck_blocked(run)
            if busy:
                self._log(run, "training run blocked by remote job")
                return self._recheck_blocked(run)
            gate_only = self._next_dispatch_is_gate_only(run.record)
            attempt_number = run.record.attempt_count + 1
            kind: RemoteJobKind = (
                "gate" if gate_only else "train" if run.record.run_kind == "weekly" else "campaign"
            )
            self._update(
                run,
                phase=RunPhase.DISPATCHING,
                attempt_count=attempt_number,
                remote_job=RemoteJob(kind=kind, attempt_number=attempt_number, dispatched_at=now),
                next_attempt_at=None,
            )
            run.first_attempt_pending = False
        self._log(run, "training run attempt dispatch kind=%s", kind)
        if gate_only:
            return self._weekly_post_success(run)
        if run.record.run_kind == "weekly":
            return self._weekly_attempt(run, attempt_number)
        return self._monthly_attempt(run, attempt_number)

    def _recheck_blocked(self, run: _Run) -> datetime:
        next_check = self._now() + RETRY_INTERVAL
        self._update(run, phase=RunPhase.BLOCKED, next_attempt_at=next_check)
        return next_check

    @staticmethod
    def _next_dispatch_is_gate_only(record: RunRecord) -> bool:
        """`gate_retry_pending`에서 `blocked`로 들어오면 마지막 원격 작업이 게이트다.
        원래 발화와 학습·캠페인 재시도는 마지막 작업이 없거나 학습·캠페인이다."""
        return record.remote_job is not None and record.remote_job.kind == "gate"

    def _find_occupier(self, run: _Run) -> str | None:
        try:
            listing = self._store.list_records()
        except RunRecordStoreError:
            self._store_failed(run)
            return None
        for other in listing.records:
            if (
                other.run_id != run.record.run_id
                and not other.is_finished
                and other.phase in _OCCUPYING_PHASES
            ):
                return other.run_id
        return None

    # ------------------------------------------------------------------ 시도

    def _listener(self, run: _Run) -> StageListener:
        def _on_stage(phase: RunPhase, job_kind: RemoteJobKind | None) -> None:
            remote_job = run.record.remote_job
            if job_kind is not None:
                remote_job = RemoteJob(
                    kind=job_kind,
                    attempt_number=run.record.attempt_count,
                    dispatched_at=self._now(),
                )
            recorded = run.record.recorded_success_combos
            if phase is RunPhase.POST_PROCESSING:
                # monthly_dispatch는 이 알림 바로 다음에 성공 지표를 남긴다. 표식을 먼저
                # 저장해 두면 보존 정책 도중 재시작해도 성공 지표를 다시 남기지 않는다.
                recorded = recorded | {MONTHLY_SUCCESS_COMBO}
            self._update(run, phase=phase, remote_job=remote_job, recorded_success_combos=recorded)

        return _on_stage

    def _weekly_attempt(self, run: _Run, attempt_number: int) -> datetime:
        record = run.record
        gate_fn = self._tracked_gate_fn(
            run,
            self._gate_fn_factory(
                record.data_as_of, make_attempt_id(record.run_id, attempt_number)
            ),
        )
        try:
            outcome = self._weekly_attempt_fn(
                record.run_id, record.data_as_of, attempt_number, self._listener(run), gate_fn
            )
        except Exception as exc:
            return self._after_gate_exception(run, exc)
        if outcome.success:
            return self._finish(run, FinalResult.SUCCEEDED, recovered=attempt_number > 1)
        stage = outcome.failure.stage if outcome.failure is not None else "training"
        if stage == "ssh":
            return self._finish(run, FinalResult.GAVE_UP_SSH, failure_stage="ssh")
        if stage == "timeout":
            return self._finish(run, FinalResult.GAVE_UP_TIMEOUT, failure_stage="timeout")
        return self._schedule_retry(run, gate_only=False, failed_stage=stage)

    def _after_gate_exception(self, run: _Run, exc: Exception) -> datetime:
        """게이트 예외의 종류로 신호를 정한다(REQ-ATR-010/011). 그 밖의 예외는 원격 상태를
        알 수 없으므로 지금 단계 그대로 원격 확인(판정표)으로 넘긴다."""
        if isinstance(exc, GateSshFailure):
            return self._finish(run, FinalResult.GAVE_UP_SSH, failure_stage="ssh")
        if isinstance(exc, GateTimeoutFailure):
            return self._finish(run, FinalResult.GAVE_UP_TIMEOUT, failure_stage="timeout")
        if isinstance(exc, GatePromotionFailure):
            return self._schedule_retry(run, gate_only=True, failed_stage="promotion_gate")
        _logger.error(
            "training run attempt raised run_id=%s phase=%s",
            run.record.run_id,
            run.record.phase.value,
            exc_info=exc,
            extra={"run_id": run.record.run_id, "attempt": run.record.attempt_count},
        )
        return self._now()

    def _monthly_attempt(self, run: _Run, attempt_number: int) -> datetime:
        record = run.record
        try:
            self._monthly_attempt_fn(
                record.run_id, record.data_as_of, attempt_number, self._listener(run)
            )
        except MonthlyCampaignRunError as exc:
            if exc.reason == "ssh":
                return self._finish(run, FinalResult.GAVE_UP_SSH, failure_stage="ssh")
            if exc.reason == "timeout":
                return self._finish(run, FinalResult.GAVE_UP_TIMEOUT, failure_stage="timeout")
            return self._schedule_retry(run, gate_only=False, failed_stage=self._train_stage(run))
        except Exception as exc:
            if run.record.phase is RunPhase.POST_PROCESSING:
                # 성공 지표는 남았고 보존 정책이 실패했다 — 캠페인 자체는 성공이다.
                _logger.error(
                    "monthly post processing failed run_id=%s",
                    record.run_id,
                    exc_info=exc,
                    extra={"run_id": record.run_id, "attempt": attempt_number},
                )
                return self._finish(run, FinalResult.SUCCEEDED, recovered=attempt_number > 1)
            return self._after_gate_exception(run, exc)
        return self._finish(run, FinalResult.SUCCEEDED, recovered=attempt_number > 1)

    def _schedule_retry(self, run: _Run, *, gate_only: bool, failed_stage: str) -> datetime:
        """REQ-ATR-008/012: 남은 횟수가 있으면 실패 확인 시각 + 15분에 예약한다.

        `failed_stage`는 이번 실패의 단계값이다(design.md §12). 재시도가 남으면
        `retry_scheduled`, 횟수를 다 썼으면 그 단계값으로 최종 `failure`를 남긴다. 실행
        기록을 못 쓰게 된 실행(REQ-ATR-003)은 더 시도하지 않으므로 이 실패가 최종이다."""
        if run.record.attempt_count >= MAX_ATTEMPTS or run.unrecorded:
            return self._finish(run, FinalResult.GAVE_UP_EXHAUSTED, failure_stage=failed_stage)
        self._metrics.record_retry_scheduled(stage=failed_stage)
        next_attempt = self._now() + RETRY_INTERVAL
        phase = RunPhase.GATE_RETRY_PENDING if gate_only else RunPhase.RETRY_PENDING
        remote_job = run.record.remote_job
        if gate_only and (remote_job is None or remote_job.kind != "gate"):
            # 다음 디스패치 종류는 `remote_job.kind`로 정해진다(`_next_dispatch_is_gate_only`).
            # 회수 후처리의 원격 확인이 게이트 전에 실패하면 마지막 작업이 아직 학습으로
            # 남아 있으므로, 단계와 같은 저장에서 게이트로 바꿔 재학습을 막는다(REQ-ATR-009).
            remote_job = RemoteJob(
                kind="gate",
                attempt_number=run.record.attempt_count,
                dispatched_at=remote_job.dispatched_at if remote_job else self._now(),
            )
        self._update(run, phase=phase, next_attempt_at=next_attempt, remote_job=remote_job)
        self._log(run, "training run retry scheduled phase=%s at=%s", phase.value, next_attempt)
        return next_attempt

    # ------------------------------------------------------------------ 회수

    def _judge(self, run: _Run) -> datetime:
        """design.md §3: `dispatching`·`remote_running`·`promoting`·`gate_running`."""
        record = run.record
        if record.phase is RunPhase.PROMOTING:
            return self._recover_weekly_success(run)
        job = record.remote_job
        if job is None:
            return self._schedule_retry(run, gate_only=False, failed_stage=self._train_stage(run))
        attempt_id = make_attempt_id(record.run_id, job.attempt_number)
        limit = job.dispatched_at + timedelta(seconds=self._timeout_seconds(job.kind))

        def _inspect(session: _RemoteSession) -> tuple[bool, int | None]:
            if session.attempt_alive(attempt_id):
                return True, None
            if job.kind == "gate":
                return False, None
            return False, session.completion_exit_code(attempt_id)

        try:
            alive, exit_code = self._probe(_inspect)
        except _SshUnavailable:
            return self._finish(run, FinalResult.GAVE_UP_SSH, failure_stage="ssh")
        except _ProbeFailed as exc:
            self._log(run, "training run remote check failed error=%s", exc)
            return self._wait_remote(run, limit)
        if alive:
            self._log(run, "training run waiting for remote kind=%s limit=%s", job.kind, limit)
            return self._wait_remote(run, limit)
        if job.kind == "gate":
            # REQ-ATR-009: 게이트 결과를 받지 못했다 — 게이트만 다시 실행한다.
            return self._schedule_retry(run, gate_only=True, failed_stage="promotion_gate")
        if exit_code == 0:
            if record.run_kind == "weekly":
                return self._recover_weekly_success(run)
            self._update(run, phase=RunPhase.POST_PROCESSING)
            return self._monthly_post_processing(run)
        # REQ-ATR-008: 실패 완료 기록, 또는 기록도 프로세스도 없음(사망).
        return self._schedule_retry(run, gate_only=False, failed_stage=self._train_stage(run))

    def _wait_remote(self, run: _Run, limit: datetime) -> datetime:
        """REQ-ATR-007/011: 그 원격 작업 자신의 디스패치 시작 + 타임아웃까지 기다린다."""
        now = self._now()
        if now >= limit:
            return self._finish(run, FinalResult.GAVE_UP_TIMEOUT, failure_stage="timeout")
        return min(now + RETRY_INTERVAL, limit)

    def _recover_weekly_success(self, run: _Run) -> datetime:
        """REQ-ATR-006: 원격 성공 후 빠진 후처리. 주간 마감 뒤에는 시작하지 않는다(OD-6)."""
        if self._now() >= run.record.deadline:
            return self._finish(run, FinalResult.GAVE_UP_DEADLINE, failure_stage="retry_deadline")
        self._log(run, "training run recovery start")
        return self._weekly_post_success(run)

    def _weekly_post_success(self, run: _Run) -> datetime:
        """스테이징이 남아 있으면 승격 복사 → 게이트, 없으면 승격 완료로 보고 게이트만
        (design.md §3 승격 완료 판정). 회수와 게이트만 재실행이 같은 길을 쓴다."""

        def _promote_if_staged(session: _RemoteSession) -> bool:
            if not session.staging_exists(run.record.run_id):
                return True
            self._update(run, phase=RunPhase.PROMOTING)
            return session.promote(run.record.run_id)

        try:
            merged_to_active = self._probe(_promote_if_staged)
        except _SshUnavailable:
            return self._finish(run, FinalResult.GAVE_UP_SSH, failure_stage="ssh")
        except _ProbeFailed as exc:
            self._log(run, "training run promotion check failed error=%s", exc)
            return self._schedule_retry(run, gate_only=True, failed_stage="promotion_gate")

        record = run.record
        attempt_id = make_attempt_id(record.run_id, record.attempt_count)
        self._update(
            run,
            phase=RunPhase.GATE_RUNNING,
            remote_job=RemoteJob(
                kind="gate", attempt_number=record.attempt_count, dispatched_at=self._now()
            ),
        )
        gate_fn = self._tracked_gate_fn(run, self._gate_fn_factory(record.data_as_of, attempt_id))
        try:
            verdicts = gate_fn(merged_to_active)
        except Exception as exc:
            return self._after_gate_exception(run, exc)
        record_gate_verdicts(self._metrics, verdicts, run_id=record.run_id, time_fn=self._time_fn)
        # 회수(재시작 뒤 후처리)나 게이트만 재실행한 시도만 이 길로 온다.
        return self._finish(run, FinalResult.SUCCEEDED, recovered=True)

    def _monthly_post_processing(self, run: _Run) -> datetime:
        """REQ-ATR-006 월간: 성공 지표 → 보존 정책. 월간 마감은 적용하지 않는다(OD-23).

        이 논리 실행의 성공 지표를 이미 남겼으면(세션 안 후처리 도중 재시작) 보존 정책만
        다시 한다. 아직이면 표식을 먼저 저장한 뒤 남긴다(REQ-ATR-021 "정확히 1회")."""
        self._log(run, "training run recovery start kind=monthly")
        recorded = run.record.recorded_success_combos
        already_recorded = MONTHLY_SUCCESS_COMBO in recorded
        if not already_recorded:
            self._update(run, recorded_success_combos=recorded | {MONTHLY_SUCCESS_COMBO})
        try:
            record_monthly_success(
                metrics=self._metrics,
                active_models_root=self._config.active_models_root,
                combos=POINT_COMBOS,
                run_id=run.record.run_id,
                time_fn=self._time_fn,
                record_success_metric=not already_recorded,
            )
        except Exception:
            _logger.error(
                "monthly post processing failed run_id=%s",
                run.record.run_id,
                exc_info=True,
                extra={"run_id": run.record.run_id, "attempt": run.record.attempt_count},
            )
        return self._finish(run, FinalResult.SUCCEEDED, recovered=True)

    def _tracked_gate_fn(self, run: _Run, gate_fn: PromotionGateFn) -> PromotionGateFn:
        """REQ-ATR-021: 게이트 판정에서 이 논리 실행이 이미 성공을 기록한 "이미 승격됨"
        조합을 빼고, 새로 성공으로 기록될 조합은 기록 전에 실행 기록에 남긴다.

        반환된 판정은 받은 쪽(runner 또는 `_weekly_post_success()`)이 그대로 기록한다.
        표식을 먼저 저장하므로, 기록과 최종 결과 저장 사이에 재시작해도 다시 실행된
        게이트의 "이미 승격됨" 조합은 또 기록되지 않는다."""

        def _tracked(merged_to_active: bool) -> Mapping[tuple[str, int, str], PromotionVerdict]:
            verdicts = gate_fn(merged_to_active)
            recorded = run.record.recorded_success_combos
            kept = {
                combo: verdict
                for combo, verdict in verdicts.items()
                if not (verdict.already_promoted and combo in recorded)
            }
            newly_succeeded = {combo for combo, verdict in kept.items() if verdict.promoted}
            if not newly_succeeded <= recorded:
                self._update(run, recorded_success_combos=recorded | newly_succeeded)
            return kept

        return _tracked

    # ------------------------------------------------------------------ 원격 확인

    def _probe[T](self, action: Callable[[_RemoteSession], T]) -> T:
        """REQ-ATR-010: WoL → 대기 → SSH(기존 재시도) 뒤 한 세션에서 `action`을 수행한다."""
        wol = send_with_retry(
            self._wol_sender, self._config.target_mac_address, max_retries=self._wol_max_retries
        )
        if not wol.success:
            raise _WolSendFailed(wol.error or "WoL 매직패킷 송신 실패")
        self._sleep_fn(self._wol_wait_seconds)
        try:
            connection = self._connection_factory()
        except Exception as exc:
            raise _ProbeFailed(f"SSH 연결 객체를 만들 수 없습니다: {exc}") from exc
        try:
            connected = connect_with_retry(
                connection,
                max_retries=self._ssh_max_retries,
                interval_seconds=self._ssh_retry_interval_seconds,
                sleep_fn=self._sleep_fn,
            )
            if not connected:
                raise _SshUnavailable()
            try:
                return action(_RemoteSession(connection, self._config))
            except _ProbeFailed:
                raise
            except Exception as exc:
                raise _ProbeFailed(f"원격 확인 실패: {exc}") from exc
        finally:
            connection.close()

    # ------------------------------------------------------------------ 기록

    def _timeout_seconds(self, kind: RemoteJobKind) -> float:
        if kind == "train":
            return float(self._config.weekly_timeout_seconds)
        if kind == "campaign":
            return float(self._config.monthly_timeout_seconds)
        return self._gate_timeout_seconds

    @staticmethod
    def _train_stage(run: _Run) -> str:
        """design.md §12: 횟수 소진의 최종 실패 신호는 마지막 실패 단계값이다."""
        return "training" if run.record.run_kind == "weekly" else "monthly_tuning"

    # @MX:NOTE: [AUTO] 최종 결과가 정해지는 유일한 지점. 최종 실패 신호(`failure`)는
    # 여기서만, 중간 실패 신호(`retry_scheduled`)는 `_schedule_retry()`에서만 남긴다
    # (design.md §12, REQ-ATR-023/024).
    def _finish(
        self,
        run: _Run,
        result: FinalResult,
        *,
        failure_stage: str | None = None,
        recovered: bool = False,
    ) -> datetime:
        """`recovered`: 회수·재시도를 거친 성공(design.md §12). 첫 시도가 세션 안에서
        성공한 경우는 `False`다 — 그 경로의 성공 기록은 이 SPEC 이전과 같다(REQ-ATR-024).

        최종 결과를 먼저 저장하고 신호를 남긴다. 사이에 재시작해도 끝난 실행은 다시
        구동되지 않으므로 신호가 두 번 남지 않는다."""
        self._update(run, final_result=result, next_attempt_at=None)
        if failure_stage is not None:
            self._metrics.record_failure(stage=failure_stage)
        if recovered:
            self._metrics.record_recovered()
        self._log(run, "training run finished result=%s", result.value)
        return self._now()

    def _update(self, run: _Run, **changes: object) -> None:
        run.record = replace(run.record, **changes)
        self._save(run)

    def _save(self, run: _Run) -> bool:
        try:
            self._store.save(run.record)
        except RunRecordStoreError:
            self._store_failed(run)
            return False
        return True

    def _store_failed(self, run: _Run) -> None:
        if run.unrecorded:
            return
        run.unrecorded = True
        self._notify_store_failure(run_id=run.record.run_id)

    def _notify_store_failure(self, *, run_id: str | None) -> None:
        """REQ-ATR-003: 자동 조치를 멈추고 운영자에게 알린다(design.md §12 `run_record`)."""
        _logger.error(
            "training run record unavailable, automatic recovery disabled run_id=%s",
            run_id,
            extra={"run_id": run_id},
        )
        self._metrics.record_failure(stage="run_record")

    def _log(self, run: _Run, message: str, *args: object) -> None:
        """REQ-ATR-023: 논리 실행 식별자와 시도 번호를 담은 구조화 로그."""
        record = run.record
        _logger.info(
            f"{message} run_id=%s attempt=%s",
            *args,
            record.run_id,
            record.attempt_count,
            extra={"run_id": record.run_id, "attempt": record.attempt_count},
        )

    def _now(self) -> datetime:
        return datetime.fromtimestamp(self._time_fn(), _KST)
