"""원격 셸 명령 실제 실행 검증 (SPEC-ANALYZER-TRAIN-RECOVERY-001 AC-ATR-004).

NAS가 조립한 원격 명령 문자열을 로컬 `/bin/zsh -c`(맥북 로그인 셸과 같은 바깥
셸)로 실제 실행한다. 학습 CLI는 `logging`으로 줄을 쓰고 지정한 코드로 끝나는
파이썬 대역으로, DB 터널 수립은 `true`로 바꾼다 — 실제 학습·SSH·모델 디렉터리는
건드리지 않는다.

운영 맥북과 같은 macOS(BSD `tee`·`pgrep`)에서만 의미가 있으므로 그 밖의 OS에서는
건너뛴다. GNU `tee`는 기본값이 파이프 쓰기 오류에서 즉시 끝나는 것이라(`--output-error`
미지정 시) Linux CI에서는 채널 단절 사례가 다르게 동작한다.
"""

import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import uuid
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pytest

from analyzer.orchestration.ssh_dispatch import (
    build_remote_campaign_dispatch_command,
    build_remote_dispatch_command,
    completion_record_path,
    parse_completion_record,
)

pytestmark = pytest.mark.skipif(
    sys.platform != "darwin"
    or not all(Path(p).exists() for p in ("/bin/bash", "/bin/zsh"))
    or shutil.which("pgrep") is None,
    reason="운영 맥북과 같은 macOS /bin/bash·/bin/zsh·pgrep에서만 실행한다",
)

_TUNNEL_LOCAL_PORT = 39991
_TUNNEL_REMOTE_PORT = 39992
"""터널 정리 trap(`pgrep -f '<로컬>:127.0.0.1:<원격>'` → `kill`)이 이 기계의 실제
DB 터널(3306)을 건드리지 않도록 쓰이지 않는 포트를 쓴다."""

_TUNNEL_REGEX = re.compile(r"ssh -f -N [^;]*@stand-in-host")
_STANDIN_LINES = 40
_PROCESS_WAIT_SECONDS = 60

_STANDIN_SOURCE = """\
import logging
import os
import sys
import time

logging.basicConfig(stream=sys.stdout, level=logging.INFO, format="%(message)s")
for index in range(int(os.environ["STANDIN_LINES"])):
    logging.info("standin line %d", index)
    time.sleep(float(os.environ["STANDIN_DELAY"]))
sys.exit(int(os.environ["STANDIN_EXIT"]))
"""


@dataclass(frozen=True)
class _Rig:
    python_path: Path
    mount_path: Path
    log_dir: Path
    done_dir: Path
    staging_root: Path


@pytest.fixture
def rig(tmp_path: Path) -> _Rig:
    standin = tmp_path / "standin.py"
    standin.write_text(_STANDIN_SOURCE, encoding="utf-8")
    python_path = tmp_path / "fake-python"
    python_path.write_text(
        f"#!/bin/bash\nexec {shlex.quote(sys.executable)} {shlex.quote(str(standin))}\n",
        encoding="utf-8",
    )
    python_path.chmod(0o755)
    mount_path = tmp_path / "mount.sh"
    mount_path.write_text("#!/bin/bash\nexit ${STANDIN_MOUNT_EXIT:-0}\n", encoding="utf-8")
    mount_path.chmod(0o755)
    return _Rig(
        python_path=python_path,
        mount_path=mount_path,
        log_dir=tmp_path / "logs",
        done_dir=tmp_path / "done",
        staging_root=tmp_path / "staging",
    )


@pytest.fixture(autouse=True)
def _tunnel_ports_unused() -> None:
    if _pgrep(f"{_TUNNEL_LOCAL_PORT}:127[.]0[.]0[.]1:{_TUNNEL_REMOTE_PORT}") != 1:
        pytest.skip("실험용 터널 포트 패턴과 일치하는 프로세스가 이미 있다")


def _pgrep(pattern: str) -> int:
    return subprocess.run(["pgrep", "-f", pattern], capture_output=True).returncode


def _env(*, exit_code: int, delay: float = 0.0, lines: int = _STANDIN_LINES, mount_exit: int = 0):
    """파이썬 대역의 환경. `PYTHON*` 변수는 지운다 — `PYTHONUNBUFFERED`가 있으면
    채널 단절 시의 종료코드 120 위험(research R-17)을 재현하지 못한다."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("PYTHON")}
    env.update(
        STANDIN_EXIT=str(exit_code),
        STANDIN_DELAY=str(delay),
        STANDIN_LINES=str(lines),
        STANDIN_MOUNT_EXIT=str(mount_exit),
    )
    return env


def _neutralize_tunnel(command: str) -> str:
    assert len(_TUNNEL_REGEX.findall(command)) == 1
    return _TUNNEL_REGEX.sub("true", command)


_COMMON = dict(
    calendar_code="KRX",
    cache_dir=Path("/nonexistent/cache"),
    feature_code_version="v1",
    db_tunnel_host="stand-in-host",
    db_tunnel_key_path=Path("/nonexistent/key"),
    mysql_database="aaa",
    mysql_trainer_password="unused",
    db_tunnel_local_port=_TUNNEL_LOCAL_PORT,
    db_tunnel_remote_port=_TUNNEL_REMOTE_PORT,
)


def _attempt_command(rig: _Rig, kind: str, run_id: str, attempt_id: str) -> str:
    if kind == "train":
        command = build_remote_dispatch_command(
            staging_models_root=rig.staging_root / run_id,
            data_as_of=date(2026, 12, 5),
            mount_script_path=rig.mount_path,
            python_executable_path=rig.python_path,
            trainer_log_base_dir=rig.log_dir,
            run_id=run_id,
            attempt_id=attempt_id,
            completion_record_dir=rig.done_dir,
            **_COMMON,  # pyright: ignore[reportArgumentType]
        )
    else:
        command = build_remote_campaign_dispatch_command(
            active_models_root=Path("/nonexistent/active"),
            data_as_of=date(2026, 11, 30),
            optuna_storage_dir=Path("/nonexistent/optuna"),
            summary_report_path=Path("/nonexistent/summary.json"),
            n_trials=100,
            mount_script_path=rig.mount_path,
            python_executable_path=rig.python_path,
            trainer_log_base_dir=rig.log_dir,
            run_id=run_id,
            attempt_id=attempt_id,
            completion_record_dir=rig.done_dir,
            **_COMMON,  # pyright: ignore[reportArgumentType]
        )
    return _neutralize_tunnel(command)


def _legacy_command(rig: _Rig, kind: str, run_id: str) -> str:
    """구현 전(`origin/main` `6df06c9`) `_wrap_with_tunnel_mount_trap()` 골격과 같은
    형태의 명령. 터널만 `true`이고, CLI 인자는 대역이 읽지 않으므로 뺐다."""
    module = "train" if kind == "train" else "campaign"
    log_path = rig.log_dir / f"trainer_{run_id}.log"
    inner = (
        f"mkdir -p {shlex.quote(str(rig.log_dir))} && "
        f"MYSQL_HOST=127.0.0.1 MYSQL_PORT={_TUNNEL_LOCAL_PORT} MYSQL_DATABASE=aaa "
        f"MYSQL_TRAINER_PASSWORD=unused TRAIN_RUN_ID={run_id} "
        f"{shlex.quote(str(rig.python_path))} -m analyzer.training.{module} "
        f"2>&1 | tee {shlex.quote(str(log_path))}"
    )
    return (
        "set -o pipefail; true; "
        f"TUNNEL_PID=$(pgrep -f '{_TUNNEL_LOCAL_PORT}:127.0.0.1:{_TUNNEL_REMOTE_PORT}'); "
        "trap 'kill $TUNNEL_PID 2>/dev/null' EXIT; "
        f"{shlex.quote(str(rig.mount_path))} && {inner}; exit $?"
    )


def _run(command: str, env: dict[str, str], *, close_after_first_line: bool = False) -> int:
    """바깥 `/bin/zsh -c`로 실행하고 셸 종료값(SSH 종료코드에 해당)을 돌려준다.

    `close_after_first_line`이면 첫 줄을 읽은 뒤 읽는 쪽을 닫아 SSH 채널 소실을
    흉내 낸다."""
    process = subprocess.Popen(
        ["/bin/zsh", "-c", command],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env=env,
        start_new_session=True,
    )
    assert process.stdout is not None
    try:
        if close_after_first_line:
            process.stdout.readline()
        else:
            process.stdout.read()
        process.stdout.close()
        return process.wait(timeout=_PROCESS_WAIT_SECONDS)
    finally:
        _kill_group(process)


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=_PROCESS_WAIT_SECONDS)


def _log_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


_EXPECTED_LOG = [f"standin line {index}" for index in range(_STANDIN_LINES)]


@pytest.mark.parametrize("kind", ["train", "campaign"])
class TestCompletionRecordUnderRealShell:
    """AC-ATR-004 (a)~(d)."""

    @pytest.mark.parametrize("python_exit", [0, 1])
    def test_channel_kept_exit_value_matches_pre_implementation_command(
        self, rig: _Rig, kind: str, python_exit: int
    ):
        """(a)·(b): 완료 기록 = 파이썬 종료코드, 셸 종료값은 구현 전 명령과 같다."""
        run_id = f"k{uuid.uuid4().hex[:12]}"
        attempt_id = f"{run_id}-a1"

        new_exit = _run(
            _attempt_command(rig, kind, run_id, attempt_id), _env(exit_code=python_exit)
        )
        legacy_exit = _run(_legacy_command(rig, kind, run_id), _env(exit_code=python_exit))

        record = completion_record_path(rig.done_dir, attempt_id).read_text(encoding="utf-8")
        assert parse_completion_record(record) == python_exit
        assert new_exit == python_exit
        assert new_exit == legacy_exit
        assert _log_lines(rig.log_dir / f"trainer_{attempt_id}.log") == _EXPECTED_LOG

    @pytest.mark.parametrize("python_exit", [0, 1])
    def test_channel_lost_after_first_line_keeps_python_exit_code(
        self, rig: _Rig, kind: str, python_exit: int
    ):
        """(c)·(d): 첫 줄 뒤 채널이 사라져도 완료 기록은 파이썬 자신의 종료코드이고,
        trainer 로그에는 대역이 쓴 모든 줄이 남는다."""
        run_id = f"c{uuid.uuid4().hex[:12]}"
        attempt_id = f"{run_id}-a1"

        _run(
            _attempt_command(rig, kind, run_id, attempt_id),
            _env(exit_code=python_exit, delay=0.02),
            close_after_first_line=True,
        )

        record = completion_record_path(rig.done_dir, attempt_id).read_text(encoding="utf-8")
        assert parse_completion_record(record) == python_exit
        assert _log_lines(rig.log_dir / f"trainer_{attempt_id}.log") == _EXPECTED_LOG
        assert not list(rig.done_dir.glob(".*.tmp"))

    def test_mount_failure_writes_no_record_and_exits_with_mount_status(self, rig: _Rig, kind: str):
        """design.md §1.1: 마운트 확인이 실패하면 파이프라인도 완료 기록도 없다."""
        run_id = f"m{uuid.uuid4().hex[:12]}"
        attempt_id = f"{run_id}-a1"

        exit_value = _run(
            _attempt_command(rig, kind, run_id, attempt_id), _env(exit_code=0, mount_exit=5)
        )

        assert exit_value == 5
        assert not completion_record_path(rig.done_dir, attempt_id).exists()
        assert not (rig.log_dir / f"trainer_{attempt_id}.log").exists()


def test_weekly_attempt_empties_previous_attempt_staging(rig: _Rig):
    """design.md §5: 재시도는 같은 논리 실행 스테이징을 비우고 쓴다."""
    run_id = f"s{uuid.uuid4().hex[:12]}"
    leftover = rig.staging_root / run_id / "leftover-from-a1.txt"
    leftover.parent.mkdir(parents=True)
    leftover.write_text("stale", encoding="utf-8")
    sibling = rig.staging_root / "other-run" / "keep.txt"
    sibling.parent.mkdir(parents=True)
    sibling.write_text("keep", encoding="utf-8")

    _run(_attempt_command(rig, "train", run_id, f"{run_id}-a2"), _env(exit_code=0))

    assert not leftover.exists()
    assert sibling.read_text(encoding="utf-8") == "keep"
