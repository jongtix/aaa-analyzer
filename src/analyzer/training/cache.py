"""로컬 디스크 Parquet 피처 캐시 (SPEC-ANALYZER-TRAIN-001 M2).

REQ-AT-030/031: 조립된 데이터셋(`dataset.assemble_dataset()` 출력)을
`features_{market}_{데이터기준일}_{피처코드버전}.parquet` 키로 MacBook
로컬 디스크에 `pyarrow` 엔진으로 캐싱한다 — TECHSPEC(2026-07-03 [D-6] 확정)
/ DATA-001 §3 / FEATURE-001 §4.6에 이미 명시된 캐시 키 관례를 그대로
따르며, 이 SPEC이 관례 자체를 재설계하지 않는다.

캐시 무효화 전략은 두 겹이다.

1. 캐시 키(REQ-AT-031): 피처 코드버전이 바뀌면 새 키 → 캐시 미스. 사람이 올리는 수동 노브.
2. 소스 지문(SPLITFIX-001 OD-6 후속): 데이터셋을 만드는 코드(`data`·`features`·`labels`
   패키지 + `training/dataset.py`)의 해시를 Parquet 파일 메타데이터에 적어 두고, 읽을 때
   지금 코드의 해시와 대조한다. 다르거나 없으면 미스로 취급해 재계산한 뒤 같은 이름으로
   덮어쓴다. 조정 로직이 바뀌었는데 버전을 안 올려서 옛 캐시가 재사용되던 문제(v0.27.4
   SPLIT 수정 직후 같은 `data_as_of` 재실행)를 사람 개입 없이 막는다.
"""

import hashlib
import os
from collections.abc import Callable
from datetime import date
from functools import lru_cache
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from analyzer.common.logging import get_logger

logger = get_logger(__name__)

# Parquet 스키마 메타데이터에 지문을 적는 키.
_FINGERPRINT_KEY = b"aaa.source_fingerprint"

# 지문 대상: 패키지 루트(`analyzer/`) 기준 상대 경로. 디렉터리는 하위 `*.py` 전체를 포함한다.
# 데이터셋 내용(조정 종가·피처·레이블)을 결정하는 코드만 넣는다 — 학습 하이퍼파라미터나
# API·오케스트레이션 코드가 바뀌어도 캐시를 버릴 이유는 없다.
_FINGERPRINT_SOURCES = ("data", "features", "labels", "training/dataset.py")


def _fingerprint_sources(root: Path, sources: tuple[str, ...]) -> str:
    """`root` 아래 `sources`에 속한 `*.py` 파일의 (상대 경로, 내용)을 SHA-256으로 묶는다."""
    files: list[Path] = []
    for relative in sources:
        target = root / relative
        files.extend(target.rglob("*.py") if target.is_dir() else [target])
    digest = hashlib.sha256()
    for file in sorted(set(files)):
        digest.update(file.relative_to(root).as_posix().encode())
        digest.update(b"\0")
        digest.update(file.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


@lru_cache(maxsize=1)
def source_fingerprint() -> str:
    """데이터셋을 만드는 코드의 소스 해시. 프로세스 수명 동안 한 번만 계산한다."""
    return _fingerprint_sources(Path(__file__).resolve().parent.parent, _FINGERPRINT_SOURCES)


def cache_key(market: str, data_as_of: date, feature_code_version: str) -> str:
    """`features_{market}_{데이터기준일}_{피처코드버전}.parquet` 캐시 파일명을 조립한다.

    REQ-AT-030 캐시 키 관례를 그대로 따른다.
    """
    return f"features_{market}_{data_as_of.isoformat()}_{feature_code_version}.parquet"


def cache_path(cache_dir: Path, market: str, data_as_of: date, feature_code_version: str) -> Path:
    """캐시 디렉터리 아래 캐시 키 파일의 전체 경로를 반환한다."""
    return cache_dir / cache_key(market, data_as_of, feature_code_version)


def load_cached_dataset(
    cache_dir: Path, market: str, data_as_of: date, feature_code_version: str
) -> pd.DataFrame | None:
    """캐시 파일이 존재하고 지금 코드의 지문과 일치하면 로드해 반환한다(REQ-AT-031).

    파일이 없거나, 지문이 없거나(지문 도입 이전 캐시), 지문이 다르면 `None`(미스)이다.
    지문 확인은 Parquet 메타데이터만 읽으므로 데이터 본문을 읽지 않는다.
    """
    path = cache_path(cache_dir, market, data_as_of, feature_code_version)
    if not path.exists():
        return None
    metadata = pq.read_schema(path).metadata or {}
    stored = metadata.get(_FINGERPRINT_KEY)
    current = source_fingerprint()
    if stored is None or stored.decode() != current:
        logger.warning(
            "dataset cache stale market=%s file=%s stored=%s current=%s",
            market,
            path.name,
            stored.decode()[:12] if stored else None,
            current[:12],
            extra={"stage_marker": True},
        )
        return None
    return pd.read_parquet(path, engine="pyarrow")


def save_dataset_to_cache(
    df: pd.DataFrame,
    cache_dir: Path,
    market: str,
    data_as_of: date,
    feature_code_version: str,
) -> Path:
    """조립된 데이터셋을 캐시 키 경로에 Parquet(`pyarrow` 엔진)로 저장한다(REQ-AT-030).

    REQ-ATR-019: 같은 디렉터리의 임시 파일에 다 쓴 뒤 `os.replace()`로 최종 이름에
    원자적으로 교체한다. 쓰기 도중 중단되면 최종 이름의 파일이 생기지 않으므로
    로더가 반쯤 쓴 파일을 읽지 않는다(`activation.py` 매니페스트 쓰기 관례와 같다).
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_path(cache_dir, market, data_as_of, feature_code_version)
    tmp_path = path.with_name(f".{path.name}.tmp")
    table = pa.Table.from_pandas(df, preserve_index=False)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), _FINGERPRINT_KEY: source_fingerprint().encode()}
    )
    pq.write_table(table, tmp_path)
    os.replace(tmp_path, path)
    return path


def assemble_dataset_cached(
    *,
    cache_dir: Path,
    market: str,
    data_as_of: date,
    feature_code_version: str,
    assemble_fn: Callable[[], pd.DataFrame],
) -> pd.DataFrame:
    """캐시를 경유해 데이터셋을 반환한다 — 히트 시 `assemble_fn`을 호출하지 않는다(REQ-AT-031).

    `assemble_fn`은 인자 없는 콜러블로, 실제 DB 조회 + `dataset.assemble_dataset()`
    호출을 감싸는 클로저다. 캐시 미스일 때만 호출되어 결과가 캐시에
    저장된다(AC-AT-004 — 동일 파라미터 재호출 시 DB 조회 함수가 재호출되지
    않아야 함).
    """
    cached = load_cached_dataset(cache_dir, market, data_as_of, feature_code_version)
    if cached is not None:
        return cached

    df = assemble_fn()
    save_dataset_to_cache(df, cache_dir, market, data_as_of, feature_code_version)
    return df
