"""원격 셸 명령 실제 실행 검증 (SPEC-ANALYZER-TRAIN-RECOVERY-001 AC-ATR-004/005).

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
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import TypedDict

import pytest

from analyzer.orchestration.gate_adapter import build_gate_remote_command
from analyzer.orchestration.ssh_dispatch import (
    build_any_remote_job_alive_command,
    build_attempt_alive_command,
    build_completion_record_read_command,
    build_remote_campaign_dispatch_command,
    build_remote_dispatch_command,
    build_staging_probe_command,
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


class _CommonArgs(TypedDict):
    """세 빌더(학습·캠페인·게이트)가 공통으로 받는 인자."""

    calendar_code: str
    cache_dir: Path
    feature_code_version: str
    db_tunnel_host: str
    db_tunnel_key_path: Path
    mysql_database: str
    mysql_trainer_password: str
    db_tunnel_local_port: int
    db_tunnel_remote_port: int


_COMMON: _CommonArgs = _CommonArgs(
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
            **_COMMON,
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
            **_COMMON,
        )
    return _neutralize_tunnel(command)


def _gate_command(rig: _Rig, attempt_id: str) -> str:
    return _neutralize_tunnel(
        build_gate_remote_command(
            active_models_root=Path("/nonexistent/active"),
            data_as_of=date(2026, 12, 5),
            attempt_id=attempt_id,
            merged_to_active=True,
            mount_script_path=rig.mount_path,
            python_executable_path=rig.python_path,
            **_COMMON,
        )
    )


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


class _Running:
    """대상 프로세스 묶음을 띄우고, 끝나면 프로세스 그룹 단위로 정리한다."""

    def __init__(self) -> None:
        self._processes: list[subprocess.Popen[bytes]] = []

    def start(self, shell: str, command: str) -> None:
        process = subprocess.Popen(
            [shell, "-c", command],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=_env(exit_code=0, delay=0.05, lines=2000),
            start_new_session=True,
        )
        self._processes.append(process)
        assert process.stdout is not None
        assert process.stdout.readline().startswith(b"standin line")

    def stop(self) -> None:
        for process in self._processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
        deadline = time.monotonic() + 10
        for process in self._processes:
            try:
                process.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                _kill_group(process)
            if process.stdout is not None:
                process.stdout.close()


@pytest.fixture
def running() -> Iterator[_Running]:
    group = _Running()
    try:
        yield group
    finally:
        group.stop()


def _check(shell: str, command: str) -> list[int]:
    """판별 명령을 단순 명령과 복합 명령(판별 셸이 살아 남는 꼴) 두 형태로 실행한다."""
    return [
        subprocess.run([shell, "-c", form], capture_output=True).returncode
        for form in (command, f"{command}; exit $?")
    ]


@pytest.mark.parametrize("check_shell", ["/bin/bash", "/bin/zsh"])
def test_two_layer_liveness_checks_under_real_shells(
    rig: _Rig, running: _Running, check_shell: str
):
    """AC-ATR-005 (a)~(d): 종료코드 0 = 실행 중, 1 = 없음. 판별 셸 자신은 대상이
    아니다 — 대상이 없을 때 두 형태 모두 1이 나오는 것으로 확인한다."""
    if _pgrep("analyzer[.]training[.]") != 1:
        pytest.skip("이 기계에서 실제 analyzer.training 프로세스가 돌고 있다")
    run_a = f"a{uuid.uuid4().hex[:12]}"
    run_b = f"b{uuid.uuid4().hex[:12]}"
    attempt_a = f"{run_a}-a1"
    attempt_b = f"{run_b}-a1"
    any_job = build_any_remote_job_alive_command()
    mine = build_attempt_alive_command(attempt_a)

    # (a) 대상 없음
    assert _check(check_shell, any_job) == [1, 1]
    assert _check(check_shell, mine) == [1, 1]

    # (d) 다른 시도 B의 학습형 명령만 실행 중
    running.start("/bin/zsh", _attempt_command(rig, "train", run_b, attempt_b))
    assert _check(check_shell, any_job) == [0, 0]
    assert _check(check_shell, mine) == [1, 1]
    running.stop()

    # (b) 시도 A의 학습형 명령(/bin/bash -c로 감싼 복합 명령) 실행 중
    running.start("/bin/zsh", _attempt_command(rig, "train", run_a, attempt_a))
    assert _check(check_shell, any_job) == [0, 0]
    assert _check(check_shell, mine) == [0, 0]
    running.stop()

    # (c) 시도 A의 게이트형 명령(zsh 복합 명령) 실행 중
    running.start("/bin/zsh", _gate_command(rig, attempt_a))
    assert _check(check_shell, any_job) == [0, 0]
    assert _check(check_shell, mine) == [0, 0]
    running.stop()

    # 띄운 프로세스가 남지 않았다.
    assert _pgrep(f"[{run_a[0]}]{run_a[1:]}") == 1
    assert _pgrep(f"[{run_b[0]}]{run_b[1:]}") == 1
    assert _check(check_shell, any_job) == [1, 1]


@pytest.mark.parametrize(
    ("mount_exit", "staged", "expected"),
    [(0, True, 0), (0, False, 1), (1, False, 2), (5, True, 2)],
    ids=["staged", "not_staged", "mount_exit_1", "mount_exit_5"],
)
def test_staging_probe_separates_unmounted_share_from_absent_staging(
    rig: _Rig, mount_exit: int, staged: bool, expected: int
):
    """design.md §3 승격 완료 판정: 마운트 확인이 실패하면 0·1이 아닌 값으로 끝나
    "스테이징 없음"(1)과 구분된다. 마운트 스크립트가 1로 끝나도 마찬가지다."""
    staging = rig.staging_root / "run-x"
    if staged:
        staging.mkdir(parents=True)
    command = build_staging_probe_command(mount_script_path=rig.mount_path, staging_dir=staging)

    result = subprocess.run(
        ["/bin/zsh", "-c", command], env=_env(exit_code=0, mount_exit=mount_exit)
    )

    assert result.returncode == expected


@pytest.mark.parametrize(
    ("mount_exit", "recorded", "expected"),
    [(0, True, 0), (0, False, 1), (1, True, 2), (5, False, 2)],
    ids=["recorded", "absent", "mount_exit_1", "mount_exit_5"],
)
def test_completion_read_separates_unmounted_share_from_absent_record(
    rig: _Rig, mount_exit: int, recorded: bool, expected: int
):
    """REQ-ATR-004: 마운트 확인이 실패하면 0·1이 아닌 값으로 끝나 "기록 없음"(`cat`의 1)과
    구분된다. 마운트가 되어 있으면 기록 내용을 그대로 내보낸다."""
    rig.done_dir.mkdir(parents=True)
    path = completion_record_path(rig.done_dir, "run-x-a1")
    if recorded:
        path.write_text("0\n", encoding="utf-8")
    command = build_completion_record_read_command(
        mount_script_path=rig.mount_path, record_path=path
    )

    result = subprocess.run(
        ["/bin/zsh", "-c", command],
        env=_env(exit_code=0, mount_exit=mount_exit),
        capture_output=True,
        text=True,
    )

    assert result.returncode == expected
    if expected == 0:
        assert parse_completion_record(result.stdout) == 0


@pytest.mark.parametrize(
    "line", ["already mounted: /Users/x/mnt/HDD_1", "mounted: /Users/x/mnt/HDD_1"]
)
def test_mount_script_output_does_not_mix_into_completion_record(tmp_path: Path, line: str):
    """REQ-ATR-004: 운영 마운트 스크립트는 성공하면서 표준 출력에 한 줄을 쓴다. SSH
    세션은 표준 출력과 표준 오류를 한 콜백으로 넘기므로(`exec_command`), 두 출력을
    합쳐 읽어도 완료 기록만 남아야 한다."""
    mount_path = tmp_path / "chatty-mount.sh"
    mount_path.write_text(
        f"#!/bin/bash\necho {shlex.quote(line)}\necho 'mount warning' >&2\nexit 0\n",
        encoding="utf-8",
    )
    mount_path.chmod(0o755)
    path = completion_record_path(tmp_path, "run-x-a1")
    path.write_text("0\n", encoding="utf-8")
    command = build_completion_record_read_command(mount_script_path=mount_path, record_path=path)

    result = subprocess.run(
        ["/bin/zsh", "-c", command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )

    assert result.returncode == 0
    assert parse_completion_record(result.stdout) == 0
