"""종료 상한 테스트 — 어떤 대기에서 멈추더라도 프로세스는 스스로 끝나야 한다.

상주 부모가 `stop_grace_period` 안에 끝나지 못하면 SIGKILL을 받고, Docker
데몬 재시작과 겹치면 `unless-stopped` 컨테이너가 다시 올라오지 않는다
(2026-12-09 장애). 실제 인터프리터 종료까지 검증해야 하므로 별도 프로세스에서
`main()`을 실행한다.
"""

import subprocess
import sys
import textwrap

import pytest

_PROCESS_TIMEOUT_SECONDS = 20

_HARNESS = textwrap.dedent(
    """
    import asyncio
    import sys
    import threading
    import time
    from unittest.mock import MagicMock

    from analyzer.api import main as main_module

    SCENARIO = sys.argv[1]


    class _Consumer:
        def __init__(self, **_kwargs):
            pass

        async def start(self):
            while True:
                try:
                    await asyncio.sleep(3600)
                except asyncio.CancelledError:
                    if SCENARIO != "consumer_swallows_cancel":
                        raise


    class _Scheduler(MagicMock):
        def shutdown(self, wait=True):
            if SCENARIO == "scheduler_job_running":
                time.sleep(3600)


    async def _serve(_self):
        await asyncio.sleep(0)
        if SCENARIO == "worker_thread_stuck":
            from concurrent.futures import ThreadPoolExecutor

            ThreadPoolExecutor(max_workers=1).submit(time.sleep, 3600)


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
        setattr(main_module, name, MagicMock())
    main_module.SchedulerRegistry = _Scheduler
    main_module.StreamConsumer = _Consumer
    main_module.uvicorn.Server.serve = _serve
    main_module.SHUTDOWN_DEADLINE_SECONDS = 1.0

    main_module.main()
    """
)


def _run_harness(scenario: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", _HARNESS, scenario],
        capture_output=True,
        text=True,
        timeout=_PROCESS_TIMEOUT_SECONDS,
        check=False,
    )


class TestShutdownDeadline:
    @pytest.mark.parametrize(
        "scenario",
        ["consumer_swallows_cancel", "scheduler_job_running", "worker_thread_stuck"],
    )
    def test_hung_shutdown_forces_process_exit(self, scenario: str) -> None:
        result = _run_harness(scenario)

        assert result.returncode == 1
        assert "shutdown deadline exceeded" in result.stdout + result.stderr

    def test_clean_shutdown_exits_zero_without_waiting_for_deadline(self) -> None:
        result = _run_harness("clean")

        assert result.returncode == 0
        assert "shutdown deadline exceeded" not in result.stdout + result.stderr
