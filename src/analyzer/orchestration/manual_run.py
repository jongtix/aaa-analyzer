"""수동 학습 실행 진입점 — `python -m analyzer.orchestration.manual_run`.

SPEC-ANALYZER-TRAIN-AUTOMATION-001: cron 자동 등록(`scheduler.py`
`register_default_jobs()`)을 하기 전, 프로덕션과 동일한 경로(WoL → SSH 디스패치
→ 마운트 확인 → DB 터널 → 학습 CLI → 프로모션)로 몇 회차 수동 실행해 결과를
확인하기 위한 진입점이다(2026-08-13 Stage 1/2 실측 검증 후 도입).

`run_training()`이 배선의 핵심이다 — cron 등록 시점에 `register_default_jobs()`에
넘길 콜백들도 인자만 다르게 채워서 이 함수를 그대로 재사용해야 한다(로직을
다시 쓰지 않는다).
"""

import argparse
import sys
from collections.abc import Callable, Mapping
from datetime import date
from pathlib import Path

from analyzer.common.logging import get_logger
from analyzer.common.trace import new_trace_id
from analyzer.orchestration.config import AutomationConfig, get_automation_config
from analyzer.orchestration.metrics import TrainingMetrics
from analyzer.orchestration.promotion_gate import PromotionVerdict
from analyzer.orchestration.run_record import StageListener
from analyzer.orchestration.runner import RunKind, RunOutcome, execute_scheduled_training_run
from analyzer.orchestration.ssh_dispatch import ParamikoSshConnection
from analyzer.orchestration.wol import UdpBroadcastWolSender

logger = get_logger(__name__)


def run_training(
    *,
    run_kind: RunKind,
    run_id: str,
    market: str,
    horizon: int,
    algorithm: str,
    data_as_of: date,
    config: AutomationConfig,
    metrics: TrainingMetrics,
    promotion_gate_fn: Callable[[bool], Mapping[tuple[str, int, str], PromotionVerdict]]
    | None = None,
    params_from_active_meta: Path | None = None,
    attempt_number: int = 1,
    stage_listener: StageListener | None = None,
    emit_failure_signal: bool = True,
) -> RunOutcome:
    """설정 로딩 이후의 배선(WoL sender·SSH 연결 팩토리)을 담당한다.

    CLI(`main()`)와 향후 cron 콜백(`register_default_jobs()`에 넘길 함수들)이
    공유하는 지점이다 — market/horizon/algorithm/data_as_of를 누가(사람 vs
    스케줄러) 결정하는지만 다를 뿐, 이 함수 자체는 동일하게 재사용된다.

    `metrics`는 호출자가 프로세스 생애주기당 한 번만 구성해 주입해야 한다 —
    `TrainingMetrics()`는 기본 전역 Prometheus 레지스트리에 메트릭을 등록하므로,
    이 함수 안에서 매 호출마다 새로 만들면 같은 프로세스에서 두 번째 호출부터
    "Duplicated timeseries" 오류로 죽는다(cron이 같은 프로세스에서 반복
    실행되므로 재사용 필수).

    `promotion_gate_fn`(REQ-ATG-006, 하위 호환 기본값 `None`): 지정되면
    `execute_scheduled_training_run()`에 그대로 전달된다(1차 배포 이후 상시
    게이트 경로). 미지정 시 기존 동작(1차 배포 이전, None 경로)이 그대로
    유지된다.

    `params_from_active_meta`(REQ-ATG-011 배선 결손 수정, 하위 호환 기본값
    `None`): 지정되면 `execute_scheduled_training_run()`에 그대로 전달된다.

    `attempt_number`·`stage_listener`(SPEC-ANALYZER-TRAIN-RECOVERY-001): 주간 cron
    재시도가 시도 번호와 진행 단계 알림을 넘기는 자리다. CLI(`main()`)는 넘기지 않으며
    새 CLI 인자도 없다 — 회수·재시도는 이 CLI를 쓰지 않는다(REQ-ATR-018).
    `emit_failure_signal`도 같은 재시도 경로가 끄는 자리다(design.md §12 — 실패 신호는
    코디네이터가 남긴다). CLI는 기본값(`True`)으로 기존처럼 실패 신호를 남긴다.
    """
    wol_sender = UdpBroadcastWolSender()

    def connection_factory() -> ParamikoSshConnection:
        return ParamikoSshConnection(
            host=config.ssh_host,
            port=config.ssh_port,
            username=config.ssh_username,
            private_key_path=config.ssh_private_key_path,
            known_hosts_path=config.known_hosts_path,
        )

    return execute_scheduled_training_run(
        run_kind=run_kind,
        run_id=run_id,
        market=market,
        horizon=horizon,
        algorithm=algorithm,
        data_as_of=data_as_of,
        config=config,
        wol_sender=wol_sender,
        connection_factory=connection_factory,
        metrics=metrics,
        promotion_gate_fn=promotion_gate_fn,
        params_from_active_meta=params_from_active_meta,
        attempt_number=attempt_number,
        stage_listener=stage_listener,
        emit_failure_signal=emit_failure_signal,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="analyzer.orchestration.manual_run",
        description=(
            "cron 자동 등록 전 수동 학습 실행 — 프로덕션과 동일한 디스패치 경로를 사용한다."
        ),
    )
    parser.add_argument("--run-kind", choices=["weekly", "monthly"], required=True)
    parser.add_argument("--market", required=True, help="예: domestic, overseas")
    parser.add_argument("--horizon", type=int, required=True)
    parser.add_argument("--algorithm", required=True)
    parser.add_argument(
        "--data-as-of",
        type=date.fromisoformat,
        required=True,
        help="YYYY-MM-DD (KST 기준)",
    )
    parser.add_argument("--run-id", default=None, help="미지정 시 자동 생성")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_id = args.run_id or new_trace_id()
    config = get_automation_config()

    logger.info(
        "manual training run start run_id=%s run_kind=%s market=%s horizon=%s "
        "algorithm=%s data_as_of=%s",
        run_id,
        args.run_kind,
        args.market,
        args.horizon,
        args.algorithm,
        args.data_as_of,
    )

    outcome = run_training(
        run_kind=args.run_kind,
        run_id=run_id,
        market=args.market,
        horizon=args.horizon,
        algorithm=args.algorithm,
        data_as_of=args.data_as_of,
        config=config,
        metrics=TrainingMetrics(),
    )

    if outcome.success:
        logger.info("manual training run success run_id=%s promoted=%s", run_id, outcome.promoted)
        return 0

    failure = outcome.failure
    logger.error(
        "manual training run failed run_id=%s stage=%s message=%s",
        run_id,
        failure.stage if failure else "unknown",
        failure.message if failure else "",
    )
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
