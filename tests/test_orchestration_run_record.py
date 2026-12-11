"""실행 기록 모델과 파일 저장소 테스트 (SPEC-ANALYZER-TRAIN-RECOVERY-001 M1).

REQ-ATR-001: 논리 실행마다 프로세스 재시작 뒤에도 남는 실행 기록을 유지한다.
REQ-ATR-003: 실행 기록을 읽거나 쓸 수 없으면 그 사실을 호출자가 구분할 수 있게
알린다 — 저장소 자신은 복구·삭제·재시도 같은 자동 조치를 하지 않는다.
"""

import json
import os
from datetime import UTC, date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from analyzer.orchestration import run_record as run_record_module
from analyzer.orchestration.run_record import (
    FinalResult,
    RemoteJob,
    RunKind,
    RunPhase,
    RunRecord,
    RunRecordStore,
    RunRecordStoreError,
    make_attempt_id,
)

_KST = timezone(timedelta(hours=9))


_DEFAULT_REMOTE_JOB = RemoteJob(
    kind="train",
    attempt_number=2,
    dispatched_at=datetime(2026, 12, 6, 1, 18, tzinfo=_KST),
)


def _make_record(
    *,
    run_id: str = "0f1e2d3c4b5a69788796a5b4c3d2e1f0",
    run_kind: RunKind = "weekly",
    data_as_of: date = date(2026, 12, 5),
    phase: RunPhase = RunPhase.REMOTE_RUNNING,
    attempt_count: int = 2,
    remote_job: RemoteJob | None = _DEFAULT_REMOTE_JOB,
    next_attempt_at: datetime | None = datetime(2026, 12, 6, 1, 36, tzinfo=_KST),
    deadline: datetime = datetime(2026, 12, 7, 9, 0, tzinfo=_KST),
    recorded_success_combos: frozenset[tuple[str, int, str]] = frozenset(
        {("domestic", 5, "xgboost"), ("overseas", 20, "lgbm")}
    ),
    final_result: FinalResult | None = None,
) -> RunRecord:
    return RunRecord(
        run_id=run_id,
        run_kind=run_kind,
        data_as_of=data_as_of,
        phase=phase,
        attempt_count=attempt_count,
        remote_job=remote_job,
        next_attempt_at=next_attempt_at,
        deadline=deadline,
        recorded_success_combos=recorded_success_combos,
        final_result=final_result,
    )


class TestRunRecordRoundTrip:
    """AC-ATR-001: 인스턴스를 버리고 같은 저장소로 새 인스턴스를 만들어도
    REQ-ATR-001 필드가 모두 원래 값 그대로 읽힌다."""

    def test_new_store_instance_reads_back_every_field_unchanged(self, tmp_path: Path):
        original = _make_record()
        RunRecordStore(tmp_path).save(original)

        reloaded = RunRecordStore(tmp_path).load(original.run_id)

        assert reloaded == original

    def test_persisted_document_carries_every_req_atr_001_field(self, tmp_path: Path):
        record = _make_record()
        RunRecordStore(tmp_path).save(record)

        document = json.loads((tmp_path / f"{record.run_id}.json").read_text(encoding="utf-8"))

        assert set(document) == {
            "schema_version",
            "run_id",
            "run_kind",
            "data_as_of",
            "phase",
            "attempt_count",
            "remote_job",
            "next_attempt_at",
            "deadline",
            "recorded_success_combos",
            "final_result",
        }
        assert document["remote_job"] == {
            "kind": "train",
            "attempt_number": 2,
            "dispatched_at": "2026-12-06T01:18:00+09:00",
        }
        assert document["recorded_success_combos"] == [
            ["domestic", 5, "xgboost"],
            ["overseas", 20, "lgbm"],
        ]

    def test_optional_fields_round_trip_as_none(self, tmp_path: Path):
        record = _make_record(
            phase=RunPhase.BLOCKED,
            attempt_count=0,
            remote_job=None,
            next_attempt_at=None,
            recorded_success_combos=frozenset(),
        )
        RunRecordStore(tmp_path).save(record)

        assert RunRecordStore(tmp_path).load(record.run_id) == record

    def test_final_result_round_trips(self, tmp_path: Path):
        record = _make_record(final_result=FinalResult.GAVE_UP_DEADLINE)
        RunRecordStore(tmp_path).save(record)

        reloaded = RunRecordStore(tmp_path).load(record.run_id)

        assert reloaded is not None
        assert reloaded.final_result is FinalResult.GAVE_UP_DEADLINE
        assert reloaded.is_finished is True

    def test_saving_again_replaces_previous_state(self, tmp_path: Path):
        store = RunRecordStore(tmp_path)
        store.save(_make_record(attempt_count=1))
        store.save(_make_record(attempt_count=3))

        reloaded = store.load(_make_record().run_id)

        assert reloaded is not None
        assert reloaded.attempt_count == 3
        assert sorted(p.name for p in tmp_path.iterdir()) == [f"{_make_record().run_id}.json"]

    def test_load_returns_none_when_record_does_not_exist(self, tmp_path: Path):
        assert RunRecordStore(tmp_path).load("deadbeef") is None


class TestRunRecordListing:
    def test_lists_every_readable_record(self, tmp_path: Path):
        store = RunRecordStore(tmp_path)
        first = _make_record(run_id="aaaa1111")
        second = _make_record(run_id="bbbb2222", run_kind="monthly", final_result=None)
        store.save(first)
        store.save(second)

        listing = store.list_records()

        assert sorted(r.run_id for r in listing.records) == ["aaaa1111", "bbbb2222"]
        assert listing.unreadable == ()

    def test_unreadable_record_is_reported_by_run_id_and_left_untouched(self, tmp_path: Path):
        """REQ-ATR-003: 읽을 수 없는 기록은 그 실행을 식별해 알릴 뿐 지우거나
        고치지 않는다 — 판정·통지는 호출자 몫이다."""
        store = RunRecordStore(tmp_path)
        store.save(_make_record(run_id="aaaa1111"))
        broken = tmp_path / "cccc3333.json"
        broken.write_text("{not json", encoding="utf-8")

        listing = store.list_records()

        assert [r.run_id for r in listing.records] == ["aaaa1111"]
        assert listing.unreadable == ("cccc3333",)
        assert broken.read_text(encoding="utf-8") == "{not json"

    def test_temporary_files_are_not_listed(self, tmp_path: Path):
        (tmp_path / ".aaaa1111.json.tmp").write_text("{}", encoding="utf-8")

        listing = RunRecordStore(tmp_path).list_records()

        assert listing.records == ()
        assert listing.unreadable == ()


class TestRunRecordStoreFailures:
    """REQ-ATR-003: 읽기·쓰기 실패는 `RunRecordStoreError` 한 가지로 드러난다."""

    def test_unconfigured_directory_fails_every_operation(self):
        store = RunRecordStore(None)

        with pytest.raises(RunRecordStoreError):
            store.save(_make_record())
        with pytest.raises(RunRecordStoreError):
            store.load("aaaa1111")
        with pytest.raises(RunRecordStoreError):
            store.list_records()

    def test_missing_directory_is_not_created(self, tmp_path: Path):
        """디렉터리를 만들어 고치지 않는다 — 볼륨이 없으면 실패로 드러나야 한다."""
        missing = tmp_path / "absent"
        store = RunRecordStore(missing)

        with pytest.raises(RunRecordStoreError):
            store.save(_make_record())
        with pytest.raises(RunRecordStoreError):
            store.list_records()
        assert not missing.exists()

    def test_corrupt_record_raises_and_file_is_kept(self, tmp_path: Path):
        path = tmp_path / "aaaa1111.json"
        path.write_text("[]", encoding="utf-8")

        with pytest.raises(RunRecordStoreError):
            RunRecordStore(tmp_path).load("aaaa1111")
        assert path.read_text(encoding="utf-8") == "[]"

    def test_record_whose_content_names_another_run_is_rejected(self, tmp_path: Path):
        """파일 이름과 내용의 실행 식별자가 다르면 어느 쪽도 믿지 않는다."""
        store = RunRecordStore(tmp_path)
        store.save(_make_record(run_id="aaaa1111"))
        (tmp_path / "aaaa1111.json").rename(tmp_path / "bbbb2222.json")

        with pytest.raises(RunRecordStoreError):
            store.load("bbbb2222")
        listing = store.list_records()
        assert listing.records == ()
        assert listing.unreadable == ("bbbb2222",)

    def test_unknown_schema_version_is_rejected(self, tmp_path: Path):
        store = RunRecordStore(tmp_path)
        record = _make_record()
        store.save(record)
        path = tmp_path / f"{record.run_id}.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        document["schema_version"] = 99
        path.write_text(json.dumps(document), encoding="utf-8")

        with pytest.raises(RunRecordStoreError):
            store.load(record.run_id)

    def test_missing_field_is_rejected(self, tmp_path: Path):
        store = RunRecordStore(tmp_path)
        record = _make_record()
        store.save(record)
        path = tmp_path / f"{record.run_id}.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        del document["deadline"]
        path.write_text(json.dumps(document), encoding="utf-8")

        with pytest.raises(RunRecordStoreError):
            store.load(record.run_id)

    @pytest.mark.skipif(os.geteuid() == 0, reason="root는 파일 모드를 무시한다")
    def test_unreadable_file_permission_raises(self, tmp_path: Path):
        store = RunRecordStore(tmp_path)
        record = _make_record()
        store.save(record)
        path = tmp_path / f"{record.run_id}.json"
        path.chmod(0o000)
        try:
            with pytest.raises(RunRecordStoreError):
                store.load(record.run_id)
        finally:
            path.chmod(0o600)

    def test_failed_replace_keeps_previous_record_and_leaves_no_temp_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        """원자적 교체: 교체 직전에 실패해도 이전 기록은 그대로 남고, 임시
        파일은 남지 않는다."""
        store = RunRecordStore(tmp_path)
        store.save(_make_record(attempt_count=1))

        def _failing_replace(_src: object, _dst: object) -> None:
            raise OSError("disk went read-only")

        monkeypatch.setattr(run_record_module.os, "replace", _failing_replace)

        with pytest.raises(RunRecordStoreError):
            store.save(_make_record(attempt_count=2))

        monkeypatch.undo()
        reloaded = store.load(_make_record().run_id)
        assert reloaded is not None
        assert reloaded.attempt_count == 1
        assert [p.name for p in tmp_path.iterdir()] == [f"{_make_record().run_id}.json"]


class TestRunRecordValidation:
    @pytest.mark.parametrize("run_id", ["", "../escape", "a/b", "-leading-dash", "has space"])
    def test_rejects_run_id_unsafe_as_file_name_or_marker(self, run_id: str):
        with pytest.raises(ValueError):
            _make_record(run_id=run_id)

    def test_rejects_naive_timestamps(self):
        with pytest.raises(ValueError):
            _make_record(deadline=datetime(2026, 12, 7, 9, 0))
        with pytest.raises(ValueError):
            _make_record(next_attempt_at=datetime(2026, 12, 6, 1, 36))
        with pytest.raises(ValueError):
            RemoteJob(kind="gate", attempt_number=1, dispatched_at=datetime(2026, 12, 6))

    @pytest.mark.parametrize(
        ("field_path", "invalid_value"),
        [(("run_kind",), "daily"), (("remote_job", "kind"), "promote")],
    )
    def test_rejects_unknown_kind_values_from_stored_documents(
        self, tmp_path: Path, field_path: tuple[str, ...], invalid_value: str
    ):
        """종류 값은 저장된 문서(JSON 문자열)에서 들어온다 — 타입 검사가 닿지 않는
        그 경로에서 런타임 검사가 알 수 없는 값을 거부한다."""
        store = RunRecordStore(tmp_path)
        record = _make_record()
        store.save(record)
        path = tmp_path / f"{record.run_id}.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        target = document
        for key in field_path[:-1]:
            target = target[key]
        target[field_path[-1]] = invalid_value
        path.write_text(json.dumps(document), encoding="utf-8")

        with pytest.raises(RunRecordStoreError):
            store.load(record.run_id)

    def test_rejects_negative_attempt_count(self):
        with pytest.raises(ValueError):
            _make_record(attempt_count=-1)

    def test_rejects_non_positive_remote_job_attempt_number(self):
        with pytest.raises(ValueError):
            RemoteJob(kind="train", attempt_number=0, dispatched_at=datetime.now(UTC))

    def test_is_finished_is_false_without_final_result(self):
        assert _make_record(final_result=None).is_finished is False


class TestMakeAttemptId:
    def test_joins_run_id_and_attempt_number(self):
        assert make_attempt_id("0f1e2d3c", 2) == "0f1e2d3c-a2"

    def test_rejects_non_positive_attempt_number(self):
        with pytest.raises(ValueError):
            make_attempt_id("0f1e2d3c", 0)

    def test_rejects_run_id_unsafe_for_remote_markers(self):
        with pytest.raises(ValueError):
            make_attempt_id("run; touch /tmp/pwned", 1)
