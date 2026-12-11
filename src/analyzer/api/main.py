"""상주 부모 프로세스를 위한 asyncio 진입점.

FastAPI 앱을 스트림 컨슈머·스케줄러와 연결하고, uvicorn으로 앱을 서빙한다.

SPEC-ANALYZER-TRAIN-GATE-001 M5(REQ-ATG-001/002/003/004/005/006): 기동 시
주간 재학습 cron 잡 하나만 등록하고 스케줄러를 기동한다 — 월간/일일 잡은
등록하지 않는다(`register_default_jobs()`는 호출하지 않는다). 필수
환경변수 누락 시 `get_automation_config()`의 `MissingConfigError`가 잡히지
않고 전파되어 기동이 실패해야 한다(G-1 fail-fast).

SPEC-ANALYZER-TRAIN-STALENESS-001 M3(REQ-ATD-005/007/010): 위 주간 배선
패턴을 참조해 일일 모델 정체 감지 cron 잡을 개별 `register_cron_job()`
호출로 추가 등록한다(`register_default_jobs()`는 여전히 호출하지 않는다).

SPEC-ANALYZER-TRAIN-TUNING-001 M7(REQ-ATT-002/003/004/013): 위 두 배선
패턴을 참조해 월간 Optuna 재튜닝 cron 잡을 개별 `register_cron_job()`
호출로 추가 등록한다(`register_default_jobs()`는 여전히 호출하지 않는다).
등록 후 `registered_jobs()`는 정확히 `["weekly-full-retrain",
"daily-staleness-check", "monthly-optuna-tuning"]` 3건이어야 한다. 월간
콜백은 `execute_scheduled_training_run()`을 경유하지 않고(REQ-ATT-013)
`monthly_dispatch.execute_monthly_campaign_run()`을 직접 호출한다 — 그
함수가 성공/실패 기록(REQ-ATT-014/015)을 이미 내부에서 수행하므로 이
콜백은 예외를 잡지 않고 그대로 전파한다.
"""

import asyncio
import contextlib
import os
import threading
import time
from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import uvicorn

from analyzer.api.app import create_app
from analyzer.common.logging import get_logger
from analyzer.common.trace import new_trace_id
from analyzer.inference.config import InferenceConfig, get_inference_config
from analyzer.inference.last_cycle import AnalyzerLastCycleRepository, warm_start_last_cycle
from analyzer.inference.metrics import InferenceMetrics
from analyzer.inference.redis_client import build_redis_client
from analyzer.orchestration.config import AutomationConfig, get_automation_config
from analyzer.orchestration.consumer import StreamConsumer
from analyzer.orchestration.gate_adapter import (
    build_gate_promotion_fn,
    compute_data_as_of,
    resolve_gate_timeout_seconds,
)
from analyzer.orchestration.manual_run import run_training
from analyzer.orchestration.metrics import TrainingMetrics
from analyzer.orchestration.monthly_dispatch import execute_monthly_campaign_run
from analyzer.orchestration.recovery import PromotionGateFn, RecoveryCoordinator
from analyzer.orchestration.run_record import RunRecordStore, StageListener, make_attempt_id
from analyzer.orchestration.runner import RunOutcome
from analyzer.orchestration.scheduler import (
    DAILY_STALENESS_CHECK_JOB_ID,
    MONTHLY_OPTUNA_TUNING_JOB_ID,
    WEEKLY_FULL_RETRAIN_JOB_ID,
    SchedulerRegistry,
    daily_staleness_check_trigger,
    monthly_optuna_tuning_trigger,
    weekly_full_retrain_trigger,
)
from analyzer.orchestration.ssh_dispatch import ParamikoSshConnection
from analyzer.orchestration.staleness import detect_stale_models
from analyzer.orchestration.wol import UdpBroadcastWolSender

logger = get_logger(__name__)

_KST = ZoneInfo("Asia/Seoul")

SHUTDOWN_DEADLINE_SECONDS = 30.0
"""종료 시작 후 프로세스가 끝나야 하는 상한. compose의 `stop_grace_period`(40초)보다
짧아야 SIGKILL 전에 스스로 끝난다."""

GRACEFUL_HTTP_SHUTDOWN_SECONDS = 5
"""uvicorn이 처리 중인 HTTP 요청을 기다리는 상한."""


def _arm_shutdown_deadline() -> None:
    """종료 상한 타이머를 켠다 — 시간 안에 끝나지 않으면 프로세스를 강제 종료한다.

    개별 await에 타임아웃을 거는 것만으로는 부족하다. `scheduler.shutdown()`은
    실행 중인 잡(학습은 수 시간)을 동기로 기다리고, 인터프리터 종료는 남은
    워커 스레드를 join한다. 데몬 스레드 타이머는 이 구간 모두에서 살아 있다.
    스스로 끝나지 못해 컨테이너가 남으면 Docker 데몬 재시작 시 `unless-stopped`
    재기동에서 빠진다(2026-12-09 장애). 정상 종료하면 데몬 스레드라 대기 없이
    함께 사라진다.
    """

    def _force_exit() -> None:
        logger.error(
            "shutdown deadline exceeded (%.0fs), forcing process exit",
            SHUTDOWN_DEADLINE_SECONDS,
        )
        os._exit(1)

    timer = threading.Timer(SHUTDOWN_DEADLINE_SECONDS, _force_exit)
    timer.daemon = True
    timer.start()


def _paramiko_connection_factory(config: AutomationConfig) -> Callable[[], ParamikoSshConnection]:
    def connection_factory() -> ParamikoSshConnection:
        return ParamikoSshConnection(
            host=config.ssh_host,
            port=config.ssh_port,
            username=config.ssh_username,
            private_key_path=config.ssh_private_key_path,
            known_hosts_path=config.known_hosts_path,
        )

    return connection_factory


def build_recovery_coordinator(
    *,
    config: AutomationConfig,
    metrics: TrainingMetrics,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> RecoveryCoordinator:
    """SPEC-ANALYZER-TRAIN-RECOVERY-001: 주간·월간 논리 실행의 판정·재시도 코디네이터.

    주간 시도는 cron 첫 시도와 같은 `run_training()` → 게이트 경로를 쓰고(REQ-ATR-018,
    `manual_run.main()`은 쓰지 않는다), 월간 시도는 `execute_monthly_campaign_run()`을
    쓴다. 세 함수 모두 실패 신호를 남기지 않고(`emit_failure_signal=False`) 실패를
    결과·예외로만 돌려준다 — 중간 실패(`retry_scheduled`)와 최종 실패(`failure`)는
    코디네이터가 정해 1회 기록한다(design.md §12). 실행 기록 디렉터리가 설정되지
    않았으면 저장소가 모든 연산을 실패로 알리고, 코디네이터는 REQ-ATR-003 경로(자동
    조치 없음 + 통지)로 동작한다."""
    connection_factory = _paramiko_connection_factory(config)

    def gate_fn_factory(data_as_of: date, attempt_id: str) -> PromotionGateFn:
        return build_gate_promotion_fn(
            config=config,
            metrics=metrics,
            data_as_of=data_as_of,
            attempt_id=attempt_id,
            connection_factory=connection_factory,
            emit_failure_signal=False,
        )

    def weekly_attempt(
        run_id: str,
        data_as_of: date,
        attempt_number: int,
        listener: StageListener,
        promotion_gate_fn: PromotionGateFn,
    ) -> RunOutcome:
        return run_training(
            run_kind="weekly",
            run_id=run_id,
            market="all",
            horizon=0,
            algorithm="all",
            data_as_of=data_as_of,
            config=config,
            metrics=metrics,
            promotion_gate_fn=promotion_gate_fn,
            params_from_active_meta=config.active_models_root,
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
            wol_sender=UdpBroadcastWolSender(),
            connection_factory=connection_factory,
            metrics=metrics,
            attempt_number=attempt_number,
            stage_listener=listener,
            emit_failure_signal=False,
        )

    return RecoveryCoordinator(
        config=config,
        metrics=metrics,
        store=RunRecordStore(config.run_record_dir),
        wol_sender=UdpBroadcastWolSender(),
        connection_factory=connection_factory,
        weekly_attempt_fn=weekly_attempt,
        monthly_attempt_fn=monthly_attempt,
        gate_fn_factory=gate_fn_factory,
        gate_timeout_seconds=resolve_gate_timeout_seconds(),
        sleep_fn=sleep_fn,
    )


def wire_weekly_retrain_job(
    scheduler: SchedulerRegistry,
    *,
    config: AutomationConfig,
    metrics: TrainingMetrics,
    coordinator: RecoveryCoordinator | None = None,
) -> None:
    """REQ-ATG-001/003/005/006: 주간 재학습 cron 잡 하나만 등록하고 스케줄러를
    기동한다 — `register_default_jobs()`(월간/일일 포함)는 호출하지 않는다
    (shall not, no-op cron 잡음 방지).

    SPEC-ANALYZER-TRAIN-RECOVERY-001: `coordinator`가 실행 기록을 만들면 발화는 그
    코디네이터가 맡는다(동시 실행 확인 → 첫 시도 → 재시도·회수). 실행 기록을 만들지
    못했거나 `coordinator`가 없으면 아래의 기존 첫 시도를 1회 수행한다(REQ-ATR-003).
    """

    def _weekly_job() -> None:
        run_id = new_trace_id()
        fired_at = datetime.now(_KST)
        fire_date = fired_at.date()
        # REQ-ATG-005: data_as_of는 발화 시점에 한 곳에서 1회 계산되어
        # run_training()과 게이트 CLI 양쪽에 동일하게 주입된다.
        data_as_of = compute_data_as_of(fire_date)
        if coordinator is not None and coordinator.fire(
            run_kind="weekly", run_id=run_id, data_as_of=data_as_of, fired_at=fired_at
        ):
            return

        def connection_factory() -> ParamikoSshConnection:
            return ParamikoSshConnection(
                host=config.ssh_host,
                port=config.ssh_port,
                username=config.ssh_username,
                private_key_path=config.ssh_private_key_path,
                known_hosts_path=config.known_hosts_path,
            )

        promotion_gate_fn = build_gate_promotion_fn(
            config=config,
            metrics=metrics,
            data_as_of=data_as_of,
            # SPEC-ANALYZER-TRAIN-RECOVERY-001 design.md §5: 원래 시도의 게이트는
            # 학습(run_training 기본 시도 번호 1)과 같은 시도 식별자로 표식한다.
            attempt_id=make_attempt_id(run_id, 1),
            connection_factory=connection_factory,
        )

        # REQ-ATG-006: 전-조합 센티널 market="all"/horizon=0/algorithm="all" —
        # 원격 학습 CLI는 조합 인자를 받지 않아 1회 호출이 전 조합을 학습하고,
        # 조합별 성공/보류 귀속은 promotion_gate_fn이 반환하는 verdict별로
        # runner.py가 수행한다(단일 실조합 값 사용 금지).
        try:
            outcome = run_training(
                run_kind="weekly",
                run_id=run_id,
                market="all",
                horizon=0,
                algorithm="all",
                data_as_of=data_as_of,
                config=config,
                metrics=metrics,
                promotion_gate_fn=promotion_gate_fn,
                # REQ-ATG-011: 활성 챔피언 사이드카(M1 리더 재사용)에서 조합별
                # 동결 하이퍼파라미터를 읽어 주간 원격 학습에 주입한다 — 게이트
                # 챌린저와 동일 파라미터로 학습하게 하는 유일한 프로덕션 배선
                # 지점(AC-ATG-011).
                params_from_active_meta=config.active_models_root,
            )
        except Exception:
            # Critical-2 수정: 게이트 실패(GatePromotionFailure)는 runner.py의
            # promotion_gate_fn 호출부에 try/except가 없어 이 지점까지 그대로
            # 전파된다 — 여기서 구조화 로거(run_id 포함)로 기록한 뒤 재발생해야
            # APScheduler 내부 로거로만 흘러가 trace_id 상관관계가 끊기는 것을
            # 막는다. metrics.record_failure()는 다시 호출하지 않는다(gate_adapter가
            # 이미 기록, 이중 기록 방지).
            logger.error("weekly training run raised run_id=%s", run_id, exc_info=True)
            raise
        if not outcome.success:
            # §B 리스크 3: 콜백 레벨에서는 metrics.record_failure()를 다시
            # 호출하지 않는다 — runner 내부 실패 4종은 handle_training_run_failure()가,
            # 게이트 실패(E-1)는 gate_adapter가 이미 기록했다(이중 기록 방지).
            logger.error("weekly training run failed run_id=%s failure=%s", run_id, outcome.failure)
            raise RuntimeError(f"weekly training run failed: run_id={run_id}")

    scheduler.register_cron_job(
        WEEKLY_FULL_RETRAIN_JOB_ID, weekly_full_retrain_trigger(), _weekly_job
    )
    scheduler.start()


def wire_daily_staleness_check_job(
    scheduler: SchedulerRegistry,
    *,
    config: AutomationConfig,
    metrics: TrainingMetrics,
) -> None:
    """REQ-ATD-005/007/010: 일일 모델 정체 감지 cron 잡 하나만 개별
    `register_cron_job()` 호출로 등록한다 — `register_default_jobs()`(월간
    잡 포함)는 호출하지 않는다(GATE-001 REQ-ATG-001과 동일 원칙 계승).

    스케줄러 기동(`start()`)은 `wire_weekly_retrain_job()`이 이미 수행하므로
    이 함수는 잡 등록만 담당한다 — 이미 기동된 스케줄러에 `start()`를
    재호출하면 `SchedulerAlreadyRunningError`가 발생하므로, `run()`에서
    `wire_weekly_retrain_job()` 다음 순서로 호출되어야 한다.
    """

    def _daily_job() -> None:
        try:
            # REQ-ATD-007: models_root/threshold_days는 config에서만 읽는다
            # — 콜백 내부에서 값을 재계산하거나 하드코딩하지 않는다.
            results = detect_stale_models(
                config.container_models_root,
                threshold_days=config.staleness_threshold_days,
            )
        except Exception:
            # REQ-ATD-010: 스캔 실패(마운트 부재/권한 거부/기타 I/O)는
            # `handle_training_run_failure()`를 경유하지 않고
            # `metrics.record_failure()`를 직접 호출해 기록한다
            # (`failure.py`의 `FailureStage` Literal이 "staleness_scan"을
            # 포함하지 않으며, `failure.py`는 이 SPEC의 PRESERVE 대상이다).
            # 예외를 삼켜 스케줄러 스레드를 조용히 죽게 하지 않는다 — 구조화
            # 로거(GATE-001 주간 잡과 동일 관례)로 기록한 뒤 재발생시킨다.
            metrics.record_failure(stage="staleness_scan")
            logger.error("daily staleness scan failed", exc_info=True)
            raise
        metrics.record_staleness_batch(results)

    scheduler.register_cron_job(
        DAILY_STALENESS_CHECK_JOB_ID, daily_staleness_check_trigger(), _daily_job
    )


def wire_monthly_optuna_tuning_job(
    scheduler: SchedulerRegistry,
    *,
    config: AutomationConfig,
    metrics: TrainingMetrics,
    coordinator: RecoveryCoordinator | None = None,
) -> None:
    """REQ-ATT-002/003/004: 월간 Optuna 재튜닝 cron 잡 하나만 개별
    `register_cron_job()` 호출로 등록한다 — `register_default_jobs()`(주간/
    일일 잡 포함)는 호출하지 않는다(GATE-001/STALENESS-001과 동일 원칙 계승).

    스케줄러 기동(`start()`)은 `wire_weekly_retrain_job()`이 이미 수행하므로
    이 함수는 잡 등록만 담당한다.

    SPEC-ANALYZER-TRAIN-RECOVERY-001: `coordinator`의 역할은 주간 잡과 같다.
    """

    def _monthly_job() -> None:
        run_id = new_trace_id()
        fired_at = datetime.now(_KST)
        fire_date = fired_at.date()
        # REQ-ATT-002: data_as_of는 발화 시점에 한 곳에서 1회 계산되어
        # execute_monthly_campaign_run()에 주입된다(주간 잡과 동일 관례).
        data_as_of = compute_data_as_of(fire_date)
        if coordinator is not None and coordinator.fire(
            run_kind="monthly", run_id=run_id, data_as_of=data_as_of, fired_at=fired_at
        ):
            return

        wol_sender = UdpBroadcastWolSender()

        def connection_factory() -> ParamikoSshConnection:
            return ParamikoSshConnection(
                host=config.ssh_host,
                port=config.ssh_port,
                username=config.ssh_username,
                private_key_path=config.ssh_private_key_path,
                known_hosts_path=config.known_hosts_path,
            )

        # REQ-ATT-013/014/015: execute_monthly_campaign_run()이 성공/실패
        # 기록(metrics.record_success/record_failure)을 이미 내부에서
        # 수행하므로, 이 콜백은 예외를 잡지 않고 그대로 전파한다(이중 기록
        # 방지 — 일일 잡의 metrics.record_failure 직접 호출 경로와 동일 원칙).
        # review finding W1: 다만 _fail()이 커버하지 않는 예상 밖 예외
        # (connection_factory() 자체의 예외 등)가 APScheduler 내부 로거로만
        # 흘러가 run_id 상관관계가 끊기지 않도록, 주간 잡(_weekly_job)과
        # 동일하게 구조화 로거로 기록한 뒤 재발생시킨다(record_failure()는
        # 여기서 다시 호출하지 않는다 — execute_monthly_campaign_run() 내부
        # 경로가 이미 기록했거나, 이 경로는 그 내부 경로 밖의 예외다).
        try:
            execute_monthly_campaign_run(
                run_id=run_id,
                data_as_of=data_as_of,
                config=config,
                wol_sender=wol_sender,
                connection_factory=connection_factory,
                metrics=metrics,
            )
        except Exception:
            logger.error("monthly training run raised run_id=%s", run_id, exc_info=True)
            raise

    scheduler.register_cron_job(
        MONTHLY_OPTUNA_TUNING_JOB_ID, monthly_optuna_tuning_trigger(), _monthly_job
    )


def _bootstrap_prometheus_multiproc_dir() -> None:
    """SPEC-ANALYZER-PIPELINE-001 §2.4: `PROMETHEUS_MULTIPROC_DIR`은 tmpfs
    마운트 위에 있어 컨테이너 재시작마다 빈 상태로 시작한다 — 디렉터리
    자체가 없으면 `multiprocess.MultiProcessCollector`(app.py `/metrics`)가
    `ValueError`로 실패하므로, `/metrics`가 서빙 가능해지기 전(uvicorn 기동
    전)에 디렉터리를 보장 생성한다. 아울러 이전 프로세스 수명의 잔존 pid
    덤프 파일(`*.db`)이 남아 있으면 현재 실행의 집계 메트릭을 오염시키므로
    함께 정리한다(aaa-infra#169). `PROMETHEUS_MULTIPROC_DIR`이 설정돼
    있지 않으면(로컬 개발/테스트) 아무 작업도 하지 않는다.
    """
    multiproc_dir = os.environ.get("PROMETHEUS_MULTIPROC_DIR")
    if not multiproc_dir:
        return
    path = Path(multiproc_dir)
    path.mkdir(parents=True, exist_ok=True)
    for stale_dump in path.glob("*.db"):
        stale_dump.unlink()


_INFERENCE_LAST_CYCLE_MARKETS: tuple[str, ...] = ("domestic", "overseas")
"""SPEC-OBSV-ANALYZER-DEADMAN-001 REQ-DMR-003 warm-start 대상 시장 —
`inference/pipeline.py`가 사이클을 발행하는 두 시장과 동일 집합이다."""


def _warm_start_inference_last_cycle(config: InferenceConfig) -> None:
    """REQ-DMR-003: 상주 부모 프로세스 기동 시 두 시장 각각의 Redis 영속
    완료 시각을 조회해 `aaa_analyzer_inference_last_cycle_seconds` 게이지를
    warm-start한다.

    **호출 순서가 중요하다** — `_bootstrap_prometheus_multiproc_dir()` 이후,
    `/metrics`가 서빙 가능해지기 전(uvicorn 기동 전)에 호출돼야 한다. 순서가
    바뀌면 부트스트랩이 이 함수가 방금 쓴 부모 자신의 pid db 파일까지
    삭제해버려 warm-start가 무의미해진다(spec.md §1.1).

    `InferenceMetrics()`는 이 함수 안에서 정확히 1회 생성된다 — 부모
    프로세스 자신의 pid에 대응하는 게이지 값을 만들어, `multiprocess_mode
    ="max"`(REQ-DMR-005) 병합 시 이 warm-start 기준선과 그 이후 자식
    프로세스가 기록하는 실제 완료 시각 중 더 최근 값이 노출되게 한다.

    Redis 조회 실패(연결 불가, 손상값 등)는 예외를 전파하지 않고 로그
    경고 후 계속 진행한다(`warm_start_last_cycle()`의 비차단 관례,
    `BatchMetricsWarmStarter` 동일 원칙 계승) — 기동 자체를 막지 않는다.
    """
    metrics = InferenceMetrics()
    redis_client = build_redis_client(config)
    try:
        repository = AnalyzerLastCycleRepository(redis_client)
        for market in _INFERENCE_LAST_CYCLE_MARKETS:
            warm_start_last_cycle(metrics, repository, market=market)
    finally:
        redis_client.close()


async def run(
    host: str = "0.0.0.0",
    port: int = 8000,
    *,
    on_shutdown_start: Callable[[], None] | None = None,
) -> None:
    """상주 부모 프로세스를 시작한다: FastAPI 앱 + cron 잡 + 스트림 컨슈머 배선.

    REQ-ATG-002(G-1): `get_automation_config()` 호출은 이 함수 진입 직후
    수행되며, `MissingConfigError`를 잡지 않는다 — 예외가 전파되어 컨테이너
    기동 자체가 실패해야 한다(CD의 `docker compose up -d --wait` + 자동
    롤백이 배포 시점에 설정 결함을 표면화한다).

    SPEC-ANALYZER-INFER-001 M1(REQ-AIF-020): `get_inference_config()`도 동일한
    fail-fast 관례를 따른다 — Redis 접속 정보가 없으면 기동이 실패한다. 반면
    Redis **연결** 실패는 컨슈머 루프의 재시도 경로가 흡수한다(일시적 두절이
    상주 프로세스를 죽이지 않는다).

    `on_shutdown_start`는 서버가 멈추고 정리를 시작하기 직전에 호출된다. 프로세스를
    강제 종료하는 상한 타이머는 진입점(`main()`)만 주입한다 — 이 코루틴을 직접
    실행하는 호출자의 프로세스는 건드리지 않는다.
    """
    config = get_automation_config()
    # REQ-ATG-004: TrainingMetrics는 프로세스당 정확히 1회 생성되어 콜백
    # 클로저에 주입된다 — 콜백 내부에서 발화 시마다 재생성하지 않는다.
    metrics = TrainingMetrics()
    scheduler = SchedulerRegistry()
    coordinator = build_recovery_coordinator(config=config, metrics=metrics)

    wire_weekly_retrain_job(scheduler, config=config, metrics=metrics, coordinator=coordinator)
    # REQ-ATD-005: wire_weekly_retrain_job()이 scheduler.start()를 이미
    # 수행했으므로, 일일 잡은 등록만(start() 재호출 없이) 뒤이어 추가한다.
    wire_daily_staleness_check_job(scheduler, config=config, metrics=metrics)
    # REQ-ATT-002: 월간 잡도 등록만(start() 재호출 없이) 뒤이어 추가한다.
    wire_monthly_optuna_tuning_job(
        scheduler, config=config, metrics=metrics, coordinator=coordinator
    )
    # SPEC-ANALYZER-TRAIN-RECOVERY-001 REQ-ATR-002: 최종 결과가 없는 실행 기록의 판정은
    # 데몬 스레드에서 돈다 — 아래 HTTP 서빙·컨슈머 기동을 막지 않는다.
    coordinator.start_resume()

    # REQ-AIF-020: 컨슈머는 무한 폴링 루프이므로 await로 붙잡지 않고 백그라운드
    # asyncio 태스크로 기동한다 — 같은 이벤트 루프에서 uvicorn과 공존한다.
    inference_config = get_inference_config()
    consumer = StreamConsumer(config=inference_config)
    consumer_task = asyncio.create_task(consumer.start())

    logger.info(
        "orchestration wired (jobs=%d, stream consumer started)",
        len(scheduler.registered_jobs()),
    )

    _bootstrap_prometheus_multiproc_dir()
    # SPEC-OBSV-ANALYZER-DEADMAN-001 REQ-DMR-003: 부트스트랩(잔존 pid db
    # 파일 삭제) 다음, `/metrics`가 서빙 가능해지기 전에 warm-start한다 —
    # 순서를 바꾸면 부트스트랩이 이 warm-start가 쓴 값을 도로 지운다.
    _warm_start_inference_last_cycle(inference_config)

    app = create_app()
    uvicorn_config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="info",
        timeout_graceful_shutdown=GRACEFUL_HTTP_SHUTDOWN_SECONDS,
    )
    server = uvicorn.Server(uvicorn_config)
    try:
        await server.serve()
    finally:
        # 아래 정리 단계와 이후의 인터프리터 종료 전체에 상한을 건다.
        if on_shutdown_start is not None:
            on_shutdown_start()
        # REQ-AIF-020: 컨슈머 태스크를 명시적으로 취소하고 종료를 기다린다 —
        # 취소를 기다리지 않으면 이벤트 루프가 닫히면서 "Task was destroyed but
        # it is pending" 경고와 함께 미확인 메시지 정리가 누락된다.
        consumer_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await consumer_task
        # 재시도·막힘 대기 중인 회수 스레드를 깨워 끝낸다 — 종료를 기다리게 하지 않는다.
        coordinator.stop()
        # REQ-ATG-001: 프로세스 종료 경로에 shutdown() 훅을 추가한다 —
        # 기존에는 종료 지점이 없었다.
        scheduler.shutdown()


def main() -> None:
    asyncio.run(run(on_shutdown_start=_arm_shutdown_deadline))


if __name__ == "__main__":
    main()
