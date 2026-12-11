"""맥 측 게이트 CLI — 챔피언 경로 해석 + 동결 하이퍼파라미터 리더 + verdict
직렬화 계약 (SPEC-ANALYZER-TRAIN-GATE-001 M1/M2, REQ-ATG-008/009/010).

`orchestration/promotion_gate.py`의 `evaluate_and_promote()`는 판정 로직이
완결되어 있으나(REQ-ATE-055~061), 그 입력 생산자(챔피언 경로 해석기, 동결
하이퍼파라미터 리더)가 프로덕션 코드에 전무하다 — 이 모듈이 최초로 배선한다.

verdict 직렬화/역직렬화 계약은 NAS 측 어댑터(`orchestration/gate_adapter.py`,
M4)와 이 모듈이 공유한다 — 양측이 같은 코드로 stdout JSON 라운드트립을
수행한다(REQ-ATG-008e).
"""

import argparse
import json
import sys
from collections.abc import Iterable, Mapping
from datetime import date
from pathlib import Path
from typing import Any

from sqlalchemy.engine import Engine

from analyzer.common.logging import get_logger
from analyzer.orchestration import activation as activation_module
from analyzer.orchestration.promotion_gate import PromotionVerdict, evaluate_and_promote
from analyzer.training import campaign as campaign_module
from analyzer.training import campaign_metrics as campaign_metrics_module
from analyzer.training import persistence as persistence_module
from analyzer.training.db import build_trainer_engine
from analyzer.training.models import HORIZONS, MARKETS

logger = get_logger(__name__)

_POINT_ALGORITHMS: tuple[str, ...] = ("lightgbm", "xgboost")


def resolve_champion_model_paths(
    models_root: Path, algorithms: tuple[str, ...] = _POINT_ALGORITHMS
) -> dict[tuple[str, int, str], Path]:
    """REQ-ATG-009: `read_activation_manifest()` + `persistence.model_dir()`/
    `model_filename()` 조합으로 활성 챔피언 아티팩트 경로 매핑을 산출한다.

    활성화 매니페스트가 없는 조합은 매핑에서 제외한다 —
    `promotion_gate.py:246-248`의 기존 스킵 동작을 보존하는 회귀 가드다.
    """
    paths: dict[tuple[str, int, str], Path] = {}
    for market in MARKETS:
        for horizon in HORIZONS:
            for algorithm in algorithms:
                manifest = activation_module.read_activation_manifest(
                    models_root, market, horizon, algorithm
                )
                if manifest is None:
                    continue
                model_path = persistence_module.model_dir(
                    models_root, market, horizon, algorithm
                ) / persistence_module.model_filename(
                    market, horizon, algorithm, manifest.trained_date
                )
                paths[(market, horizon, algorithm)] = model_path
    return paths


def _list_active_trained_dates(
    models_root: Path, market: str, horizon: int, algorithm: str
) -> list[date]:
    """(market,horizon,algorithm) 조합의 active 경로에 남아있는 trained_date
    목록을 파일명 관례에서 파싱한다 — `persistence.py`는 무수정이며(PRESERVE),
    `staleness.py`와 동일하게 파일명 관례를 독립적으로 파싱한다."""
    directory = persistence_module.model_dir(models_root, market, horizon, algorithm)
    if not directory.exists():
        return []
    dates: list[date] = []
    for path in directory.iterdir():
        if not path.is_file() or path.suffix == ".sha256":
            continue
        trained_date_str = path.stem.rsplit("_", 1)[-1]
        try:
            dates.append(date.fromisoformat(trained_date_str))
        except ValueError:
            continue
    return dates


def warn_dangling_champions(
    models_root: Path, champion_model_paths: Mapping[tuple[str, int, str], Path]
) -> None:
    """REQ-ATG-009: 매니페스트가 가리키는 trained_date가 2단계 보존 정책에
    의해 아카이브로 이동된 조합에 대해 `detect_dangling_manifest()`(ATE
    REQ-ATE-054 — 현재 호출자 0건) 경유 경고 로그를 발행한다."""
    for market, horizon, algorithm in champion_model_paths:
        manifest = activation_module.read_activation_manifest(
            models_root, market, horizon, algorithm
        )
        if manifest is None:
            continue
        active_dates = _list_active_trained_dates(models_root, market, horizon, algorithm)
        if activation_module.detect_dangling_manifest(manifest, active_dates):
            logger.warning(
                "dangling activation manifest market=%s horizon=%s algorithm=%s trained_date=%s",
                market,
                horizon,
                algorithm,
                manifest.trained_date,
            )


def read_frozen_hyperparameters(
    models_root: Path, market: str, horizon: int, algorithm: str
) -> Mapping[str, Any] | None:
    """REQ-ATG-010: 챔피언 아티팩트 `.meta.json` 사이드카에서
    `frozen_hyperparameters`를 조합별로 읽는다.

    챔피언 매니페스트/사이드카/필드 중 어느 하나라도 부재하면 경고 로그를
    발행하고 `None`을 반환한다(호출자는 라이브러리 기본값으로 폴백) —
    게이트 전체를 실패시키지 않는다.
    """
    manifest = activation_module.read_activation_manifest(models_root, market, horizon, algorithm)
    if manifest is None:
        return None
    model_path = persistence_module.model_dir(
        models_root, market, horizon, algorithm
    ) / persistence_module.model_filename(market, horizon, algorithm, manifest.trained_date)
    sidecar_path = campaign_metrics_module.sidecar_path_for(model_path)
    if not sidecar_path.exists():
        logger.warning(
            "frozen hyperparameters sidecar missing market=%s horizon=%s algorithm=%s path=%s",
            market,
            horizon,
            algorithm,
            sidecar_path,
        )
        return None
    payload = json.loads(sidecar_path.read_text(encoding="utf-8"))
    frozen = payload.get("frozen_hyperparameters")
    if not frozen:
        logger.warning(
            "frozen_hyperparameters field missing or empty market=%s horizon=%s algorithm=%s",
            market,
            horizon,
            algorithm,
        )
        return None
    return frozen


_STANDING_GATE_PATH = "standing_gate"
"""`promotion_gate.evaluate_and_promote()`가 매니페스트 `promotion_basis.path`에 남기는 값."""


def _verdict_item(verdict: PromotionVerdict) -> dict[str, Any]:
    item: dict[str, Any] = {
        "market": verdict.market,
        "horizon": verdict.horizon,
        "algorithm": verdict.algorithm,
        "promoted": verdict.promoted,
        "challenger_rank_ic": verdict.challenger_rank_ic,
        "champion_rank_ic": verdict.champion_rank_ic,
        "challenger_trained_date": verdict.challenger_trained_date.isoformat(),
    }
    if verdict.already_promoted:
        # REQ-ATR-017: 구버전 역직렬화는 위 7개 키만 읽으므로 이 키를 무시한다. 일반
        # 판정에는 넣지 않아 그 JSON은 이 SPEC 이전과 같다.
        item["already_promoted"] = True
    return item


def serialize_verdicts(verdicts: Mapping[tuple[str, int, str], PromotionVerdict]) -> str:
    """REQ-ATG-008e: `PromotionVerdict` 매핑을 stdout 단일 JSON 문서로
    직렬화한다 — NAS 측 어댑터와 공유하는 계약."""
    payload = [_verdict_item(verdict) for verdict in verdicts.values()]
    return json.dumps(payload, ensure_ascii=False)


def deserialize_verdicts(raw: str) -> dict[tuple[str, int, str], PromotionVerdict]:
    """`serialize_verdicts()`의 역함수 — NAS 측 어댑터가 stdout에서 받은
    JSON 문서를 `PromotionVerdict` 매핑으로 복원한다."""
    payload = json.loads(raw)
    verdicts: dict[tuple[str, int, str], PromotionVerdict] = {}
    for item in payload:
        verdict = PromotionVerdict(
            market=item["market"],
            horizon=item["horizon"],
            algorithm=item["algorithm"],
            promoted=item["promoted"],
            challenger_rank_ic=item["challenger_rank_ic"],
            champion_rank_ic=item["champion_rank_ic"],
            challenger_trained_date=date.fromisoformat(item["challenger_trained_date"]),
            already_promoted=item.get("already_promoted", False) is True,
        )
        verdicts[(verdict.market, verdict.horizon, verdict.algorithm)] = verdict
    return verdicts


def find_already_promoted(
    models_root: Path,
    combos: Iterable[tuple[str, int, str]],
    data_as_of: date,
) -> dict[tuple[str, int, str], PromotionVerdict]:
    """SPEC-ANALYZER-TRAIN-RECOVERY-001 REQ-ATR-021(design.md §7): 상시 게이트가 이미
    `data_as_of` 모델로 승격한 조합을 "이미 승격됨" 판정으로 돌려준다.

    매니페스트의 `trained_date`가 `data_as_of`이고 `promotion_basis.path`가 상시 게이트인
    조합만 해당한다. 비교 지표는 그 승격 때 기록한 `promotion_basis` 값을 그대로 쓴다
    (REQ-ATR-017 — 구버전 NAS가 이 항목을 일반 승격으로 기록해도 값이 유효하다). 지표가
    빠진 매니페스트는 채울 값이 없으므로 이전처럼 판정 대상으로 남긴다."""
    found: dict[tuple[str, int, str], PromotionVerdict] = {}
    for market, horizon, algorithm in combos:
        manifest = activation_module.read_activation_manifest(
            models_root, market, horizon, algorithm
        )
        if manifest is None or manifest.trained_date != data_as_of:
            continue
        basis = manifest.promotion_basis
        challenger_rank_ic = basis.get("challenger_rank_ic")
        champion_rank_ic = basis.get("champion_rank_ic")
        if (
            basis.get("path") != _STANDING_GATE_PATH
            or not isinstance(challenger_rank_ic, (int, float))
            or not isinstance(champion_rank_ic, (int, float))
        ):
            continue
        found[(market, horizon, algorithm)] = PromotionVerdict(
            market=market,
            horizon=horizon,
            algorithm=algorithm,
            promoted=True,
            challenger_rank_ic=float(challenger_rank_ic),
            champion_rank_ic=float(champion_rank_ic),
            challenger_trained_date=data_as_of,
            already_promoted=True,
        )
        logger.info(
            "gate combo already promoted for data_as_of, not judged again "
            "market=%s horizon=%s algorithm=%s data_as_of=%s",
            market,
            horizon,
            algorithm,
            data_as_of,
            extra={"stage_marker": True},
        )
    return found


def run_gate(
    *,
    trainer_engine: Engine,
    models_root: Path,
    cache_dir: Path,
    data_as_of: date,
    feature_code_version: str,
    calendar_code: str,
    merged_to_active: bool,
) -> dict[tuple[str, int, str], PromotionVerdict]:
    """M2: 게이트 CLI 본체 — `campaign._assemble_campaign_dataset()`(캐시
    재사용) + `build_trainer_engine()`으로 시장별 패널을 조립하고, 동결
    하이퍼파라미터의 조합별 상이 가능성(§B 리스크 1)에 대응해 (market,horizon)
    단위로 `evaluate_and_promote()`를 반복 호출한 뒤 verdict를 병합한다.

    `evaluate_and_promote()`의 `lgbm_params`/`xgb_params`는 호출 1회당 단일
    매핑이며 `train_pooled_models()`가 그 값을 4개 조합 전부에 균일 적용하므로
    (`models.py` 계약), (market,horizon)별로 상이한 동결 파라미터를 반영하려면
    호출을 분리해야 한다 — 함수 계약은 무수정, 호출 패턴만 변경한다.

    SPEC-ANALYZER-TRAIN-RECOVERY-001 REQ-ATR-021: 같은 `data_as_of`로 다시 실행하면 상시
    게이트가 이미 승격한 조합은 판정하지 않고 "이미 승격됨"으로 돌려준다
    (`find_already_promoted()`). 그 조합의 매니페스트는 쓰지 않는다.
    """
    panel_by_market = {
        market: campaign_module._assemble_campaign_dataset(
            trainer_engine, market, cache_dir, data_as_of, feature_code_version, calendar_code
        )
        for market in MARKETS
    }

    champion_model_paths = resolve_champion_model_paths(models_root)
    warn_dangling_champions(models_root, champion_model_paths)

    # REQ-ATR-021: 이미 승격된 조합은 판정·매니페스트 갱신 대상에서 뺀다(게이트 멱등).
    already_promoted = find_already_promoted(models_root, champion_model_paths, data_as_of)
    champion_model_paths = {
        combo: path for combo, path in champion_model_paths.items() if combo not in already_promoted
    }

    merged_verdicts: dict[tuple[str, int, str], PromotionVerdict] = dict(already_promoted)
    for market in MARKETS:
        for horizon in HORIZONS:
            combo_champion_paths = {
                key: path
                for key, path in champion_model_paths.items()
                if key[0] == market and key[1] == horizon
            }
            if not combo_champion_paths:
                continue
            try:
                lgbm_params = read_frozen_hyperparameters(models_root, market, horizon, "lightgbm")
                xgb_params = read_frozen_hyperparameters(models_root, market, horizon, "xgboost")
                verdicts = evaluate_and_promote(
                    models_root=models_root,
                    panel_by_market=panel_by_market,
                    champion_model_paths=combo_champion_paths,
                    challenger_trained_date=data_as_of,
                    merged_to_active=merged_to_active,
                    lgbm_params=lgbm_params,
                    xgb_params=xgb_params,
                )
            except Exception:  # noqa: BLE001 — 조합별 격리(High-2 수정)
                # High-2 수정: 한 (market,horizon) 조합의 실패(예: 매니페스트는
                # 있으나 아티팩트가 디스크에서 실제로 사라진 경우)가 다른 조합의
                # verdict까지 전부 폐기시키지 않는다 — 이 조합만 건너뛰고 나머지
                # 조합은 계속 판정한다. 이 스킵은 챔피언 부재로 인한 정상 스킵
                # (AC-ATG-009)과 다른 상태이므로 원인을 명시한 경고 로그로 구분한다.
                logger.warning(
                    "gate combo evaluation failed, skipping market=%s horizon=%s",
                    market,
                    horizon,
                    exc_info=True,
                )
                continue
            merged_verdicts.update(verdicts)
    return merged_verdicts


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """REQ-ATG-008: `train.py` CLI 인자 관례를 계승한다."""
    parser = argparse.ArgumentParser(prog="analyzer.training.gate")
    parser.add_argument("--models-root", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--data-as-of", type=date.fromisoformat, required=True)
    parser.add_argument("--feature-code-version", required=True)
    parser.add_argument("--calendar-code", default="KRX")
    parser.add_argument("--merged-to-active", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """REQ-ATG-008e: verdict를 stdout 단일 JSON 문서로 출력한다 — 진행 로그는
    구조화 로거(stderr)로 분리한다(§B 리스크 2, stdout 오염 회피)."""
    args = parse_args(argv)
    engine = build_trainer_engine()

    try:
        verdicts = run_gate(
            trainer_engine=engine,
            models_root=args.models_root,
            cache_dir=args.cache_dir,
            data_as_of=args.data_as_of,
            feature_code_version=args.feature_code_version,
            calendar_code=args.calendar_code,
            merged_to_active=args.merged_to_active,
        )
    except Exception as exc:  # noqa: BLE001 — CLI 진입점 최상위 캐치-올(종료코드 신호 계약)
        logger.error("gate CLI failed: %s", exc, exc_info=True)
        return 1

    print(serialize_verdicts(verdicts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
