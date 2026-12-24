"""`trading_signals` INSERT-ONLY 기록 + `model_version` 포맷 조립
(SPEC-ANALYZER-INFER-001 M5, REQ-AIF-100, design.md §4).

`analyzer` 계정은 `trading_signals`에 대해 INSERT 권한만 보유한다(UPDATE
없음 → ODKU 불가, TECHSPEC §4 접근 보안) — 동일 (stock_id, trade_date,
horizon) 키 재삽입 시도는 UNIQUE 키 위반(`IntegrityError`)이 정상적인
"이미 처리됨" 신호이며, 이를 캐치해 스킵으로 처리한다(재추론 재실행에
대한 유일한 방어선, AC-AIF-017).

이 모듈은 score/confidence 등 값 자체를 계산하지 않는다 — 그 값은
`inference/resolution.py`(G3 score 컬럼)·`inference/scoring.py`(G4
confidence)가 이미 산출한 결과를 `TradingSignalRow`로 조립해 전달받는다
(관심사 분리, AC-AIF-017 worked example은 이미 계산된 값을 입력으로
가정한다).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from zoneinfo import ZoneInfo

from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError

from analyzer.inference.boundaries_store import BoundarySet

_KST = ZoneInfo("Asia/Seoul")
"""CLAUDE.md 공통 규칙: 모든 타임스탬프는 KST(Asia/Seoul) 기준(`orchestration/
scheduler.py`·`orchestration/staleness.py`와 동일 관례)."""

_INSERT_TRADING_SIGNAL_SQL = text(
    "INSERT INTO trading_signals "
    "(stock_id, trade_date, horizon, score, p10, p90, lgbm_score, xgb_score, "
    "signal_class, confidence, regime_suppressed, model_version, created_at, updated_at) "
    "VALUES (:stock_id, :trade_date, :horizon, :score, :p10, :p90, :lgbm_score, "
    ":xgb_score, :signal_class, :confidence, :regime_suppressed, :model_version, "
    ":created_at, :created_at)"
)
"""V43(SPEC-ANALYZER-SCHEMA-001) 컬럼 계약. `created_at`/`updated_at`은
DDL DEFAULT가 없어 애플리케이션 레벨로 기록해야 하며(V43 코멘트), INSERT-ONLY
시맨틱상 실질 갱신은 발생하지 않으므로(REQ-ASCH-009) 두 컬럼에 동일한
삽입 시각을 채운다. `lgbm_score`/`p10`/`p90`은 V48 마이그레이션(2026-09-10
NAS 라이브 적용 확인)으로 NULL을 허용한다 — `xgb_score`는 V48이 다루지
않은 별개 컬럼이며 여전히 NOT NULL이다(§ Residual-risk)."""


class InsertOutcome:
    """`insert_trading_signal()` 반환값 — 단순 문자열 상수(테스트/향후
    `InferenceMetrics`(M8) 소비용, 새 예외 타입을 도입하지 않는다)."""

    INSERTED = "inserted"
    SKIPPED_DUPLICATE = "skipped_duplicate"


def format_model_version(market: str, horizon: int, algo: str, trained_date: date) -> str:
    """`model_version` 자유 텍스트 포맷(REQ-AIF-100): `{market}_{horizon}_{algo}_{trained_date}`.

    `training/persistence.model_filename()`과 동일한 세그먼트 순서(확장자만
    없음) — FK가 아니다(SCHEMA-001 관례). 앙상블 조합은 `algo="ensemble"`
    (REQ-AIF-040), 단독 전략은 그 알고리즘명(REQ-AIF-041)을 사용한다.
    """
    return f"{market}_{horizon}_{algo}_{trained_date.isoformat()}"


def format_horizon_label(horizon: int) -> str:
    """`trading_signals.horizon`(VARCHAR(3)) 저장 형식 — "D20"/"D60".

    `format_model_version()`의 순수 정수 표기와는 별개 표현이다 — DB
    컬럼 코멘트("추론 기간 — D20/D60")가 요구하는 형식으로만 변환한다.
    """
    return f"D{horizon}"


@dataclass(frozen=True, slots=True)
class TradingSignalRow:
    """`trading_signals` 1행 — INSERT 대상 컬럼 전체(REQ-AIF-040/041/090/100).

    `lgbm_score`/`xgb_score` 중 하나는 단독 전략 조합(G3, REQ-AIF-041)에서
    `None`일 수 있다 — `resolution.compute_score_columns()`가 이미 그
    규칙을 적용해 산출한 값을 그대로 전달받는다(재계산하지 않는다).
    """

    stock_id: int
    trade_date: date
    horizon: int
    score: float
    p10: float
    p90: float
    lgbm_score: float | None
    xgb_score: float | None
    signal_class: str
    confidence: float
    model_version: str
    regime_suppressed: bool = False
    """REQ-AIF-090: 체제 판정 로직이 아직 구현되지 않았으므로 항상 FALSE로
    고정 기록한다(REGIME-OBSV-001 소관, 훅 지점만 남겨둔다)."""


def insert_trading_signal(engine: Engine, row: TradingSignalRow) -> str:
    """`trading_signals`에 INSERT-ONLY로 기록한다(REQ-AIF-100, AC-AIF-017).

    UNIQUE(stock_id, trade_date, horizon) 위반은 "이미 처리됨" 정상 신호로
    캐치-스킵한다(재추론 재실행에 대한 유일한 방어선) — 프로세스는
    크래시하지 않는다. 반환값은 `InsertOutcome.INSERTED` 또는
    `InsertOutcome.SKIPPED_DUPLICATE`.
    """
    inserted_at = datetime.now(_KST)
    with engine.begin() as conn:
        try:
            conn.execute(
                _INSERT_TRADING_SIGNAL_SQL,
                {
                    "stock_id": row.stock_id,
                    "trade_date": row.trade_date,
                    "horizon": format_horizon_label(row.horizon),
                    "score": row.score,
                    "p10": row.p10,
                    "p90": row.p90,
                    "lgbm_score": row.lgbm_score,
                    "xgb_score": row.xgb_score,
                    "signal_class": row.signal_class,
                    "confidence": row.confidence,
                    "regime_suppressed": row.regime_suppressed,
                    "model_version": row.model_version,
                    "created_at": inserted_at,
                },
            )
        except IntegrityError:
            return InsertOutcome.SKIPPED_DUPLICATE
    return InsertOutcome.INSERTED


PRICE_BAND_BOUNDARY_SETS: tuple[BoundarySet, ...] = (BoundarySet.PROMOTE, BoundarySet.DEMOTE)
"""`signal_price_bands`에 저장하는 경계 세트 — 스윕의 저장 대상과 `is_sweep_complete()`의
완료 판정이 같은 목록을 쓴다."""

_SELECT_PRICE_BAND_EXISTS_SQL = text(
    "SELECT 1 FROM signal_price_bands "
    "WHERE stock_id = :stock_id AND trade_date = :trade_date AND horizon = :horizon "
    "AND boundary_set = :boundary_set LIMIT 1"
)
"""REQ-AIF-111: (stock_id, trade_date, horizon, boundary_set) 4-튜플 단위
사전 존재 확인 — 존재하면 그 boundary_set 전체를 스킵한다(band_seq 단위
부분 재삽입 금지)."""

_INSERT_PRICE_BAND_SQL = text(
    "INSERT INTO signal_price_bands "
    "(stock_id, trade_date, horizon, boundary_set, band_seq, price_low, price_high, "
    "signal_class, regime_suppressed, model_version, created_at) "
    "VALUES (:stock_id, :trade_date, :horizon, :boundary_set, :band_seq, :price_low, "
    ":price_high, :signal_class, :regime_suppressed, :model_version, :created_at)"
)
"""V44(SPEC-ANALYZER-SCHEMA-001) 컬럼 계약. `trading_signals`와 달리
`updated_at` 컬럼이 없다(INSERT-ONLY 전제가 스키마에도 반영됨)."""


@dataclass(frozen=True, slots=True)
class PriceBandRow:
    """`signal_price_bands` 1행 — 밴드 스윕(`inference/sweep.py`, M6)이
    산출한 (price_low, price_high, signal_class) 조각 하나에 대응한다
    (REQ-AIF-110/111)."""

    stock_id: int
    trade_date: date
    horizon: int
    boundary_set: str
    band_seq: int
    price_low: float
    price_high: float
    signal_class: str
    model_version: str
    regime_suppressed: bool = False
    """REQ-AIF-090: `trading_signals`와 동일하게 항상 FALSE로 고정 기록한다."""


def insert_signal_price_bands(engine: Engine, rows: Sequence[PriceBandRow]) -> str:
    """`signal_price_bands`에 (stock_id, trade_date, horizon, boundary_set)
    단위로 사전 SELECT 후 일괄 INSERT한다(REQ-AIF-111, AC-AIF-019).

    `rows`는 모두 동일한 (stock_id, trade_date, horizon, boundary_set)에
    속해야 한다 — 이 함수는 그 4-튜플이 이미 존재하면 `rows` 전체를
    스킵하고(부분 밴드 세트 혼재 방지), 존재하지 않으면 `rows`를 band_seq
    순서 그대로 **같은 트랜잭션**에서 일괄 INSERT한다. 사전 SELECT와 실제
    INSERT 사이의 TOCTOU 간극에서 동시 실행 프로세스가 먼저 삽입을
    완료하면 `IntegrityError`가 발생하는데, 이 경우 트랜잭션 전체가
    롤백되므로(부분 삽입 없음) `trading_signals`와 동일하게 "이미 처리됨"
    신호로 캐치-스킵한다.
    """
    if not rows:
        raise ValueError("rows는 비어 있을 수 없다")

    first = rows[0]
    inserted_at = datetime.now(_KST)
    try:
        with engine.begin() as conn:
            exists = conn.execute(
                _SELECT_PRICE_BAND_EXISTS_SQL,
                {
                    "stock_id": first.stock_id,
                    "trade_date": first.trade_date,
                    "horizon": format_horizon_label(first.horizon),
                    "boundary_set": first.boundary_set,
                },
            ).first()
            if exists is not None:
                return InsertOutcome.SKIPPED_DUPLICATE

            for row in rows:
                conn.execute(
                    _INSERT_PRICE_BAND_SQL,
                    {
                        "stock_id": row.stock_id,
                        "trade_date": row.trade_date,
                        "horizon": format_horizon_label(row.horizon),
                        "boundary_set": row.boundary_set,
                        "band_seq": row.band_seq,
                        "price_low": row.price_low,
                        "price_high": row.price_high,
                        "signal_class": row.signal_class,
                        "regime_suppressed": row.regime_suppressed,
                        "model_version": row.model_version,
                        "created_at": inserted_at,
                    },
                )
    except IntegrityError:
        return InsertOutcome.SKIPPED_DUPLICATE
    return InsertOutcome.INSERTED


_SELECT_PRICE_CURVE_EXISTS_SQL = text(
    "SELECT 1 FROM signal_price_curves "
    "WHERE stock_id = :stock_id AND trade_date = :trade_date AND horizon = :horizon LIMIT 1"
)
"""SPEC-SIGNAL-PRICECURVE-001 REQ-002: (stock_id, trade_date, horizon) 3-튜플
단위 사전 존재 확인 — `boundary_set` 차원이 없다(plan.md §B-2, M1 DDL에
그 컬럼이 없음)."""

_INSERT_PRICE_CURVE_SQL = text(
    "INSERT INTO signal_price_curves "
    "(stock_id, trade_date, horizon, prev_close, grid_step_pct, curve, model_version, created_at) "
    "VALUES (:stock_id, :trade_date, :horizon, :prev_close, :grid_step_pct, :curve, "
    ":model_version, :created_at)"
)
"""V50(SPEC-SIGNAL-PRICECURVE-001 M1) 컬럼 계약. `signal_price_bands`와
마찬가지로 `updated_at` 컬럼이 없다(INSERT-ONLY). `curve`는 네이티브
`JSON` 컬럼 — 바인딩 시 `json.dumps()`로 직렬화한 텍스트를 전달한다
(이 컬럼 타입을 쓰는 다른 선례가 레포에 없어, SQLAlchemy raw `text()` +
JSON 텍스트 바인딩이라는 표준 패턴을 그대로 적용한다)."""


@dataclass(frozen=True, slots=True)
class PriceCurveRow:
    """`signal_price_curves` 1행 — 밴드 스윕(`inference/sweep.py`,
    `sweep_price_partitions_with_curve()`)이 산출한 그리드별 (price, score)
    전체를 담는다(REQ-PRICECURVE-001/002/003). `signal_price_bands`와 달리
    `boundary_set`/`band_seq`가 없다 — PROMOTE/DEMOTE가 공유하는 평가 1회의
    원값이며 (stock_id, trade_date, horizon)당 1행이다."""

    stock_id: int
    trade_date: date
    horizon: int
    prev_close: float
    grid_step_pct: float
    curve: Sequence[Mapping[str, float]]
    """`[{"price": ..., "score": ...}, ...]` — 그리드 오름차순(REQ-PRICECURVE-003).
    억제 전 원값이며 `regime_suppressed` 분기가 없다(plan.md M1 DDL 결정)."""
    model_version: str


def insert_signal_price_curve(engine: Engine, row: PriceCurveRow) -> str:
    """`signal_price_curves`에 (stock_id, trade_date, horizon) 단위로 사전
    SELECT 후 INSERT한다(REQ-PRICECURVE-002, `insert_signal_price_bands()`와
    같은 멱등 패턴). `signal_price_bands`와 달리 한 번에 쓰는 행이 정확히
    1개라 band_seq 반복이 없다 — 호출당 1행.
    """
    inserted_at = datetime.now(_KST)
    try:
        with engine.begin() as conn:
            exists = conn.execute(
                _SELECT_PRICE_CURVE_EXISTS_SQL,
                {
                    "stock_id": row.stock_id,
                    "trade_date": row.trade_date,
                    "horizon": format_horizon_label(row.horizon),
                },
            ).first()
            if exists is not None:
                return InsertOutcome.SKIPPED_DUPLICATE

            conn.execute(
                _INSERT_PRICE_CURVE_SQL,
                {
                    "stock_id": row.stock_id,
                    "trade_date": row.trade_date,
                    "horizon": format_horizon_label(row.horizon),
                    "prev_close": row.prev_close,
                    "grid_step_pct": row.grid_step_pct,
                    "curve": json.dumps(list(row.curve)),
                    "model_version": row.model_version,
                    "created_at": inserted_at,
                },
            )
    except IntegrityError:
        return InsertOutcome.SKIPPED_DUPLICATE
    return InsertOutcome.INSERTED


# @MX:NOTE: [AUTO] 완료 판정은 `model_version`을 보지 않는다 — 저장 함수의 사전 조회와 같은
# 조건이라, 그 사이 모델이 바뀌어도 DB에 남는 결과는 스윕을 다시 돌렸을 때와 같다.
# @MX:SPEC: SPEC-ANALYZER-INFER-003 REQ-AIV-008/009
def is_sweep_complete(engine: Engine, *, stock_id: int, trade_date: date, horizon: int) -> bool:
    """(종목, 거래일, horizon)의 PROMOTE·DEMOTE 밴드와 가격 곡선이 모두 저장돼 있는지
    조회한다. 하나라도 없으면 `False`다.

    한 경계 세트의 밴드는 한 트랜잭션으로 저장되므로 행이 하나라도 있으면 그 세트는
    완성본이다. 곡선은 별도 트랜잭션이라 밴드만 있고 곡선이 없는 상태가 생길 수 있다.
    """
    key = {
        "stock_id": stock_id,
        "trade_date": trade_date,
        "horizon": format_horizon_label(horizon),
    }
    lookups = [
        (_SELECT_PRICE_BAND_EXISTS_SQL, {**key, "boundary_set": boundary_set.value})
        for boundary_set in PRICE_BAND_BOUNDARY_SETS
    ]
    lookups.append((_SELECT_PRICE_CURVE_EXISTS_SQL, key))
    with engine.connect() as conn:
        return all(conn.execute(sql, params).scalar() == 1 for sql, params in lookups)
