"""src/analyzer/training/cache.py Parquet 피처 캐시 테스트 (SPEC-ANALYZER-TRAIN-001 M2).

REQ-AT-030(Parquet `pyarrow` 엔진 저장)/REQ-AT-031(캐시 히트 시 DB 재조회
회피)을 검증한다. AC-AT-004의 worked example(동일 파라미터 2회 호출 시
2번째 호출에서 DB 조회 함수가 호출되지 않아야 함)을 그대로 구현한다.
"""

from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pyarrow.parquet as pq
import pytest

from analyzer.training.cache import (
    assemble_dataset_cached,
    cache_key,
    cache_path,
    load_cached_dataset,
    save_dataset_to_cache,
    source_fingerprint,
)


class TestCacheKey:
    """REQ-AT-030: 캐시 키 형식 `features_{market}_{데이터기준일}_{피처코드버전}.parquet`."""

    def test_formats_cache_key(self):
        key = cache_key("domestic", date(2026, 8, 8), "v1")

        assert key == "features_domestic_2026-08-08_v1.parquet"

    def test_cache_path_joins_dir_and_key(self, tmp_path: Path):
        path = cache_path(tmp_path, "overseas", date(2026, 8, 8), "v2")

        assert path == tmp_path / "features_overseas_2026-08-08_v2.parquet"


class TestSaveAndLoadCachedDataset:
    """REQ-AT-030/031: pyarrow 엔진 저장 + 존재 시 재사용."""

    def test_save_then_load_roundtrip(self, tmp_path: Path):
        df = pd.DataFrame({"trade_date": [date(2026, 8, 8)], "label_D20": [0.05]})

        saved_path = save_dataset_to_cache(df, tmp_path, "domestic", date(2026, 8, 8), "v1")
        loaded = load_cached_dataset(tmp_path, "domestic", date(2026, 8, 8), "v1")

        assert saved_path.exists()
        assert loaded is not None
        pd.testing.assert_frame_equal(loaded, df)

    def test_load_returns_none_when_cache_missing(self, tmp_path: Path):
        loaded = load_cached_dataset(tmp_path, "domestic", date(2026, 8, 8), "v1")

        assert loaded is None

    def test_save_creates_missing_cache_dir(self, tmp_path: Path):
        cache_dir = tmp_path / "nested" / "cache"
        df = pd.DataFrame({"trade_date": [date(2026, 8, 8)]})

        saved_path = save_dataset_to_cache(df, cache_dir, "domestic", date(2026, 8, 8), "v1")

        assert saved_path.exists()


class TestAtomicCacheWrite:
    """REQ-ATR-019: 쓰기가 끝난 파일만 최종 캐시 이름으로 보인다."""

    def test_ac_atr_019_interrupted_write_leaves_no_loadable_cache(self, tmp_path: Path):
        # Arrange — Parquet 쓰기가 일부 바이트를 쓴 뒤 예외로 중단되도록 만든다.
        df = pd.DataFrame({"trade_date": [date(2026, 8, 8)], "label_D20": [0.05]})

        def _partial_write_then_fail(_table: object, where: Path, **_kwargs: object) -> None:
            Path(where).write_bytes(b"PAR1-partial")
            raise OSError("디스크 쓰기 중단")

        # Act
        with (
            patch("analyzer.training.cache.pq.write_table", side_effect=_partial_write_then_fail),
            pytest.raises(OSError, match="디스크 쓰기 중단"),
        ):
            save_dataset_to_cache(df, tmp_path, "domestic", date(2026, 8, 8), "v1")

        # Assert
        assert load_cached_dataset(tmp_path, "domestic", date(2026, 8, 8), "v1") is None
        assert not cache_path(tmp_path, "domestic", date(2026, 8, 8), "v1").exists()


class TestAssembleDatasetCached:
    """AC-AT-004: 동일 파라미터 2회 호출 시 2번째 호출에서 DB 조회 함수가 호출되지 않는다."""

    def test_second_call_does_not_invoke_assemble_fn(self, tmp_path: Path):
        db_query_mock = MagicMock(
            return_value=pd.DataFrame({"trade_date": [date(2026, 8, 8)], "label_D20": [0.1]})
        )

        first = assemble_dataset_cached(
            cache_dir=tmp_path,
            market="domestic",
            data_as_of=date(2026, 8, 8),
            feature_code_version="v1",
            assemble_fn=db_query_mock,
        )
        second = assemble_dataset_cached(
            cache_dir=tmp_path,
            market="domestic",
            data_as_of=date(2026, 8, 8),
            feature_code_version="v1",
            assemble_fn=db_query_mock,
        )

        assert db_query_mock.call_count == 1
        pd.testing.assert_frame_equal(first, second)

    def test_different_feature_code_version_is_a_cache_miss(self, tmp_path: Path):
        """REQ-AT-031: 캐시 무효화는 캐시 키(피처코드버전)에 내장된다."""
        db_query_mock = MagicMock(
            side_effect=[
                pd.DataFrame({"trade_date": [date(2026, 8, 8)], "label_D20": [0.1]}),
                pd.DataFrame({"trade_date": [date(2026, 8, 8)], "label_D20": [0.2]}),
            ]
        )

        assemble_dataset_cached(
            cache_dir=tmp_path,
            market="domestic",
            data_as_of=date(2026, 8, 8),
            feature_code_version="v1",
            assemble_fn=db_query_mock,
        )
        assemble_dataset_cached(
            cache_dir=tmp_path,
            market="domestic",
            data_as_of=date(2026, 8, 8),
            feature_code_version="v2",
            assemble_fn=db_query_mock,
        )

        assert db_query_mock.call_count == 2


class TestSourceFingerprint:
    """OD-6 후속: 캐시가 어떤 조정·피처·레이블 로직으로 만들어졌는지 소스 해시로 식별한다."""

    def test_fingerprint_is_stable_hex_digest(self):
        first = source_fingerprint()
        second = source_fingerprint()

        assert first == second
        assert len(first) == 64
        int(first, 16)

    def test_fingerprint_changes_when_covered_source_changes(self, tmp_path: Path):
        from analyzer.training.cache import _fingerprint_sources

        package = tmp_path / "pkg"
        (package / "data").mkdir(parents=True)
        (package / "data" / "split.py").write_text("RULE = 1\n", encoding="utf-8")

        before = _fingerprint_sources(package, ("data",))
        (package / "data" / "split.py").write_text("RULE = 2\n", encoding="utf-8")
        after = _fingerprint_sources(package, ("data",))

        assert before != after

    def test_fingerprint_ignores_files_outside_coverage(self, tmp_path: Path):
        from analyzer.training.cache import _fingerprint_sources

        package = tmp_path / "pkg"
        (package / "data").mkdir(parents=True)
        (package / "api").mkdir()
        (package / "data" / "split.py").write_text("RULE = 1\n", encoding="utf-8")
        (package / "api" / "main.py").write_text("A = 1\n", encoding="utf-8")

        before = _fingerprint_sources(package, ("data",))
        (package / "api" / "main.py").write_text("A = 2\n", encoding="utf-8")
        after = _fingerprint_sources(package, ("data",))

        assert before == after


class TestFingerprintInvalidation:
    """파일명이 같아도 만든 코드가 다르면 미스로 취급해 재계산하고 덮어쓴다."""

    def _df(self, value: float) -> pd.DataFrame:
        return pd.DataFrame({"trade_date": [date(2026, 8, 8)], "label_D20": [value]})

    def test_save_records_fingerprint_in_parquet_metadata(self, tmp_path: Path):
        path = save_dataset_to_cache(self._df(0.1), tmp_path, "domestic", date(2026, 8, 8), "v2")

        metadata = pq.read_schema(path).metadata

        assert metadata[b"aaa.source_fingerprint"].decode() == source_fingerprint()

    def test_load_returns_none_when_fingerprint_differs(self, tmp_path: Path):
        save_dataset_to_cache(self._df(0.1), tmp_path, "domestic", date(2026, 8, 8), "v2")

        with patch("analyzer.training.cache.source_fingerprint", return_value="changed"):
            loaded = load_cached_dataset(tmp_path, "domestic", date(2026, 8, 8), "v2")

        assert loaded is None

    def test_load_returns_none_when_cache_has_no_fingerprint(self, tmp_path: Path):
        # 지문 도입 이전에 만들어진 캐시(v1/v2 파일)는 지문이 없어 미스여야 한다.
        legacy = cache_path(tmp_path, "domestic", date(2026, 8, 8), "v2")
        self._df(0.1).to_parquet(legacy, engine="pyarrow", index=False)

        assert load_cached_dataset(tmp_path, "domestic", date(2026, 8, 8), "v2") is None

    def test_stale_cache_is_recomputed_and_overwritten(self, tmp_path: Path):
        assemble_fn = MagicMock(side_effect=[self._df(0.1), self._df(0.2)])
        kwargs = {
            "cache_dir": tmp_path,
            "market": "domestic",
            "data_as_of": date(2026, 8, 8),
            "feature_code_version": "v2",
            "assemble_fn": assemble_fn,
        }

        assemble_dataset_cached(**kwargs)
        with patch("analyzer.training.cache.source_fingerprint", return_value="changed"):
            recomputed = assemble_dataset_cached(**kwargs)
            hit = assemble_dataset_cached(**kwargs)

        assert assemble_fn.call_count == 2
        assert recomputed["label_D20"].iloc[0] == 0.2
        assert hit["label_D20"].iloc[0] == 0.2
        assert len(list(tmp_path.glob("features_*.parquet"))) == 1
