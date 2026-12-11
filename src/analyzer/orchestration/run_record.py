"""실행 기록 모델과 파일 저장소 (SPEC-ANALYZER-TRAIN-RECOVERY-001 M1).

REQ-ATR-001: 주간·월간 예약 실행(논리 실행)마다 프로세스 재시작 뒤에도 남는
실행 기록을 유지한다. 저장 위치는 NAS의 analyzer 전용 쓰기 볼륨이며(design.md
§9), 컨테이너 안 경로는 `AutomationConfig.run_record_dir`로 주입된다.

REQ-ATR-003: 실행 기록을 읽거나 쓸 수 없으면 모든 연산이 `RunRecordStoreError`를
던진다. 저장소는 손상된 파일을 지우거나 고치지 않고, 디렉터리를 만들지도 않으며,
재시도하지도 않는다 — 그 실행에 자동 조치를 하지 않고 운영자에게 알리는 판단은
호출자(판정·재시도 계층)의 몫이다.

쓰기는 같은 디렉터리의 임시 파일에 쓴 뒤 `os.replace()`로 교체한다
(`activation.py` `_atomic_write_json()` 관례). NAS 전원 차단·디스크 이탈에서도
반쯤 쓰인 기록이 남지 않도록 교체 전에 `fsync`한다.
"""

import json
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, get_args

from analyzer.common.logging import get_logger

_logger = get_logger(__name__)

SCHEMA_VERSION = 1

RunKind = Literal["weekly", "monthly"]
RemoteJobKind = Literal["train", "campaign", "gate"]

_IDENTIFIER_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
"""논리 실행·시도 식별자에 허용하는 문자.

식별자는 실행 기록 파일 이름, 원격 완료 기록·trainer 로그 파일 이름, 원격
`pgrep -f` 패턴(design.md §5)에 그대로 들어간다. 경로 구분자·셸 메타문자·정규식
메타문자가 없어야 그 세 곳에서 따로 이스케이프하지 않아도 안전하다. 운영
`run_id`는 `uuid4().hex`(32자 16진수)라 항상 통과한다."""

_RECORD_SUFFIX = ".json"
_TEMP_SUFFIX = ".tmp"


class RunPhase(StrEnum):
    """design.md §2 논리 실행 상태 중 최종 결과 이전의 진행 단계."""

    BLOCKED = "blocked"
    DISPATCHING = "dispatching"
    REMOTE_RUNNING = "remote_running"
    PROMOTING = "promoting"
    GATE_RUNNING = "gate_running"
    POST_PROCESSING = "post_processing"
    RETRY_PENDING = "retry_pending"
    GATE_RETRY_PENDING = "gate_retry_pending"


StageListener = Callable[[RunPhase, RemoteJobKind | None], None]
"""원격 사슬의 진행 단계 알림. 원격 작업을 새로 시작할 때는 그 종류를 함께 넘기고
(디스패치 시작 시각의 기준), 원격 작업이 없는 단계(승격 복사, 월간 후처리)는 `None`을
넘긴다. `runner`·`monthly_dispatch`가 호출하고 실행 기록 갱신은 받는 쪽이 한다."""


class FinalResult(StrEnum):
    """design.md §2 최종 결과. 실행 기록을 쓸 수 없는 경우(`unrecorded`)는
    정의상 저장할 수 없으므로 여기에 두지 않는다."""

    SUCCEEDED = "succeeded"
    GAVE_UP_SSH = "gave_up_ssh"
    GAVE_UP_TIMEOUT = "gave_up_timeout"
    GAVE_UP_EXHAUSTED = "gave_up_exhausted"
    GAVE_UP_DEADLINE = "gave_up_deadline"


class RunRecordStoreError(RuntimeError):
    """REQ-ATR-003: 실행 기록을 읽거나 쓸 수 없다."""


# @MX:ANCHOR: [AUTO] 식별자 문자 검사 — 실행 기록 파일 이름, 원격 완료 기록·trainer
# 로그 이름, 원격 `pgrep -f` 시도 표식 패턴이 모두 이 검사에 기대어 따로 이스케이프하지 않는다.
# @MX:REASON: fan_in >= 3(run_record, ssh_dispatch, gate_adapter). 허용 문자를 넓히면 세 곳의
# 셸·정규식 안전성이 함께 깨진다.
def validate_identifier(value: str, *, what: str) -> str:
    """식별자가 파일 이름·원격 셸·`pgrep` 패턴에 그대로 넣어도 안전한지 검사한다."""
    if _IDENTIFIER_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{what}에 허용되지 않는 문자가 있습니다: {value!r}")
    return value


# @MX:ANCHOR: [AUTO] 시도 식별자 `<run_id>-a<n>` 생성 — 학습·캠페인·게이트 표식과 trainer
# 로그·완료 기록 이름이 같은 값을 써야 회수 경로가 시도를 찾는다.
# @MX:REASON: fan_in >= 3(runner, monthly_dispatch, api.main). 형식을 바꾸면 이미 떠 있는
# 원격 프로세스의 표식·완료 기록과 어긋난다.
def make_attempt_id(run_id: str, attempt_number: int) -> str:
    """design.md §5: 시도 식별자 `<run_id>-a<n>`. 원래 시도가 1번이다."""
    validate_identifier(run_id, what="run_id")
    if attempt_number < 1:
        raise ValueError(f"시도 번호는 1 이상이어야 합니다: {attempt_number}")
    return f"{run_id}-a{attempt_number}"


def _require_aware(value: datetime | None, *, what: str) -> None:
    if value is not None and value.utcoffset() is None:
        raise ValueError(f"{what}는 시간대가 있는 시각이어야 합니다: {value!r}")


@dataclass(frozen=True, slots=True)
class RemoteJob:
    """REQ-ATR-001: 현재 원격 작업의 종류와 그 작업의 디스패치 시작 시각.

    대기 상한(REQ-ATR-007)은 이 작업 자신의 `dispatched_at`부터 센다."""

    kind: RemoteJobKind
    attempt_number: int
    dispatched_at: datetime

    def __post_init__(self) -> None:
        if self.kind not in get_args(RemoteJobKind):
            raise ValueError(f"알 수 없는 원격 작업 종류: {self.kind!r}")
        if self.attempt_number < 1:
            raise ValueError(f"시도 번호는 1 이상이어야 합니다: {self.attempt_number}")
        _require_aware(self.dispatched_at, what="dispatched_at")


@dataclass(frozen=True, slots=True)
class RunRecord:
    """REQ-ATR-001: 논리 실행 1건의 영속 상태.

    `attempt_count`는 디스패치한 시도 수다(design.md §3 — 디스패치할 때 센다).
    `recorded_success_combos`는 이 논리 실행에서 성공을 이미 기록한
    (시장, horizon, 알고리즘) 조합이다(REQ-ATR-021의 "정확히 1회" 근거)."""

    run_id: str
    run_kind: RunKind
    data_as_of: date
    phase: RunPhase
    attempt_count: int
    remote_job: RemoteJob | None
    next_attempt_at: datetime | None
    deadline: datetime
    recorded_success_combos: frozenset[tuple[str, int, str]]
    final_result: FinalResult | None

    def __post_init__(self) -> None:
        validate_identifier(self.run_id, what="run_id")
        if self.run_kind not in get_args(RunKind):
            raise ValueError(f"알 수 없는 실행 종류: {self.run_kind!r}")
        if self.attempt_count < 0:
            raise ValueError(f"시도 횟수는 0 이상이어야 합니다: {self.attempt_count}")
        _require_aware(self.next_attempt_at, what="next_attempt_at")
        _require_aware(self.deadline, what="deadline")

    @property
    def is_finished(self) -> bool:
        return self.final_result is not None


@dataclass(frozen=True, slots=True)
class RunRecordListing:
    """`list_records()` 결과. 읽지 못한 기록은 버리지 않고 실행 식별자로 알린다."""

    records: tuple[RunRecord, ...]
    unreadable: tuple[str, ...]


def _to_document(record: RunRecord) -> dict[str, Any]:
    remote_job = record.remote_job
    return {
        "schema_version": SCHEMA_VERSION,
        "run_id": record.run_id,
        "run_kind": record.run_kind,
        "data_as_of": record.data_as_of.isoformat(),
        "phase": record.phase.value,
        "attempt_count": record.attempt_count,
        "remote_job": None
        if remote_job is None
        else {
            "kind": remote_job.kind,
            "attempt_number": remote_job.attempt_number,
            "dispatched_at": remote_job.dispatched_at.isoformat(),
        },
        "next_attempt_at": None
        if record.next_attempt_at is None
        else record.next_attempt_at.isoformat(),
        "deadline": record.deadline.isoformat(),
        "recorded_success_combos": [
            list(combo) for combo in sorted(record.recorded_success_combos)
        ],
        "final_result": None if record.final_result is None else record.final_result.value,
    }


def _optional_datetime(value: Any) -> datetime | None:
    return None if value is None else datetime.fromisoformat(value)


def _from_document(document: Mapping[str, Any]) -> RunRecord:
    if document["schema_version"] != SCHEMA_VERSION:
        raise ValueError(f"지원하지 않는 schema_version: {document['schema_version']!r}")
    raw_job = document["remote_job"]
    remote_job = (
        None
        if raw_job is None
        else RemoteJob(
            kind=raw_job["kind"],
            attempt_number=int(raw_job["attempt_number"]),
            dispatched_at=datetime.fromisoformat(raw_job["dispatched_at"]),
        )
    )
    final_result = document["final_result"]
    return RunRecord(
        run_id=document["run_id"],
        run_kind=document["run_kind"],
        data_as_of=date.fromisoformat(document["data_as_of"]),
        phase=RunPhase(document["phase"]),
        attempt_count=int(document["attempt_count"]),
        remote_job=remote_job,
        next_attempt_at=_optional_datetime(document["next_attempt_at"]),
        deadline=datetime.fromisoformat(document["deadline"]),
        recorded_success_combos=frozenset(
            (str(market), int(horizon), str(algorithm))
            for market, horizon, algorithm in document["recorded_success_combos"]
        ),
        final_result=None if final_result is None else FinalResult(final_result),
    )


class RunRecordStore:
    """논리 실행마다 `<directory>/<run_id>.json` 파일 1개를 둔다.

    `directory`가 `None`이면(설정 없음 — 볼륨이 아직 마운트되지 않은 배포)
    모든 연산이 `RunRecordStoreError`를 던진다. 호출자는 이 한 가지 예외로
    REQ-ATR-003 경로를 탄다."""

    def __init__(self, directory: Path | None) -> None:
        self._directory = directory

    def _require_directory(self) -> Path:
        if self._directory is None:
            raise RunRecordStoreError("실행 기록 디렉터리가 설정되지 않았습니다")
        return self._directory

    def _path_for(self, run_id: str) -> Path:
        validate_identifier(run_id, what="run_id")
        return self._require_directory() / f"{run_id}{_RECORD_SUFFIX}"

    def save(self, record: RunRecord) -> None:
        path = self._path_for(record.run_id)
        temp_path = path.with_name(f".{path.name}{_TEMP_SUFFIX}")
        payload = json.dumps(_to_document(record), indent=2, ensure_ascii=False)
        try:
            with temp_path.open("w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp_path, path)
        except OSError as exc:
            temp_path.unlink(missing_ok=True)
            _logger.error("run record write failed path=%s error=%s", path, exc)
            raise RunRecordStoreError(f"실행 기록을 쓸 수 없습니다: {path}") from exc

    def load(self, run_id: str) -> RunRecord | None:
        path = self._path_for(run_id)
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as exc:
            _logger.error("run record read failed path=%s error=%s", path, exc)
            raise RunRecordStoreError(f"실행 기록을 읽을 수 없습니다: {path}") from exc
        record = self._parse(path, text)
        if record.run_id != run_id:
            # 파일 이름과 내용이 가리키는 실행이 다르면 어느 쪽도 믿을 수 없다.
            _logger.error("run record id mismatch path=%s run_id=%s", path, record.run_id)
            raise RunRecordStoreError(f"실행 기록의 run_id가 파일 이름과 다릅니다: {path}")
        return record

    def list_records(self) -> RunRecordListing:
        directory = self._require_directory()
        try:
            # glob()은 없는 디렉터리에도 빈 결과를 돌려주므로 먼저 확인한다.
            if not directory.is_dir():
                raise NotADirectoryError(str(directory))
            paths = sorted(directory.glob(f"*{_RECORD_SUFFIX}"))
        except OSError as exc:
            _logger.error("run record listing failed directory=%s error=%s", directory, exc)
            raise RunRecordStoreError(
                f"실행 기록 디렉터리를 읽을 수 없습니다: {directory}"
            ) from exc

        records: list[RunRecord] = []
        unreadable: list[str] = []
        for path in paths:
            run_id = path.name.removesuffix(_RECORD_SUFFIX)
            try:
                record = self._parse(path, path.read_text(encoding="utf-8"))
            except OSError, RunRecordStoreError:
                _logger.error("run record unreadable path=%s", path)
                unreadable.append(run_id)
                continue
            if record.run_id != run_id:
                # 파일 이름과 내용이 가리키는 실행이 다르면 어느 쪽도 믿을 수 없다.
                _logger.error("run record id mismatch path=%s run_id=%s", path, record.run_id)
                unreadable.append(run_id)
                continue
            records.append(record)
        return RunRecordListing(records=tuple(records), unreadable=tuple(unreadable))

    @staticmethod
    def _parse(path: Path, text: str) -> RunRecord:
        try:
            document = json.loads(text)
            if not isinstance(document, dict):
                raise TypeError("실행 기록 최상위가 객체가 아닙니다")
            return _from_document(document)
        except (ValueError, KeyError, TypeError) as exc:
            _logger.error("run record invalid path=%s error=%s", path, exc)
            raise RunRecordStoreError(f"실행 기록 형식이 올바르지 않습니다: {path}") from exc
