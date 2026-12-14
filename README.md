# aaa-analyzer

AAA(Algorithmic Alpha Advisor) Phase 2 ML 분석 서비스. 시장 데이터 기반 피처 계산·레이블링·학습·추론을 담당하는 Python/FastAPI 서비스.

> 본 레포의 현재 상태는 SPEC-ANALYZER-FOUNDATION-001(스캐폴딩 + 프로세스 골격 + CI/CD 기반) +
> SPEC-ANALYZER-SCHEMA-001(DB 스키마 정합) + SPEC-ANALYZER-DATA-001(DB 읽기 계층 + SPLIT/DIVIDEND
> 가격 조정 엔진) + SPEC-ANALYZER-FEATURE-001(기술적 지표 25종 + 수급 피처 15종 + 가격파생/동결 분류
> 레지스트리) + SPEC-ANALYZER-LABEL-001(실현 수익률 기반 연속 레이블 생성 — T+H as-of 가격 조정,
> 거래정지·상장폐지 NaN 처리, purge gap) + SPEC-ANALYZER-TRAIN-001(FEATURE-001/LABEL-001 산출물로
> 데이터셋을 조립하고 purged expanding-window walk-forward 검증을 수행, LightGBM+XGBoost ×
> 시장 2종 × 예측기간 2종의 pooled 모델 16개(quantile 보조 모델 8개 포함) + Optuna 하이퍼파라미터
> 튜닝을 학습해 앙상블 점수·신뢰도를 산출하고 SHA-256 무결성 검증과 2단계 보존 정책으로 모델을
> 영속화하는 학습 코어) + SPEC-ANALYZER-TRAIN-AUTOMATION-001(WoL 매직패킷 기동 + SSH 원격
> 디스패치 + MySQL 터널 + APScheduler cron 스케줄링(주간/월간 학습 + 일일 모델 정체 감지) +
> Prometheus 계측 + 통합 실패 처리 경로로 TRAIN-001 학습 스크립트를 원격 자동화) +
> SPEC-ANALYZER-TRAIN-EVAL-001(역사적 Walk-Forward 캠페인으로 시장×horizon×algorithm 8개 조합의
> 표본외 성능을 주간 폴드 단위로 측정하고, 롤링 집계 기반 안정화 게이트 통과 조합에 대해 챔피언을
> 선정해 활성화 매니페스트 기반 1차 배포 + 상시 챔피언/챌린저 게이트로 이어지는 오프라인 검증/배포
> 계층) + SPEC-ANALYZER-TRAIN-TUNING-001(매월 1일 06:00 KST `monthly-optuna-tuning` cron으로
> 캠페인 CLI를 원격 재사용 디스패치해 Optuna 하이퍼파라미터를 재튜닝하고, 조합별 보존 정책 +
> 운영자 수동 롤백 CLI로 안전망을 갖춘 3번째 cron 잡) + SPEC-ANALYZER-INFER-001(매니페스트 기반
> 모델 해석 + 등급 경계 실측 + 피처 조립·예측·score/신뢰도 산출 + `trading_signals`/
> `signal_price_bands` INSERT + `stream:signal:{market}` 발행 + Prometheus 계측의 9개
> 완성 순수 모듈) + SPEC-ANALYZER-PIPELINE-001(그 9개 모듈을 실제 종단간 흐름으로 조립하는
> `inference/pipeline.py` 오케스트레이션 계층 신설 — `python -m analyzer.inference --market
> <market>`가 실제로 추론을 수행하며, 자식 프로세스 종료 후에도 메트릭이 부모의 `/metrics`에서
> 관측되도록 Prometheus 공식 멀티프로세스 모드를 도입) + SPEC-ANALYZER-TRAIN-RECOVERY-001(학습 실행
> 기록과 원격 완료 기록으로, analyzer 재시작 뒤 이미 끝난 결과를 재학습 없이 회수하고 실패한 실행은
> 15분 간격으로 최대 3회 재시도한다. 주간은 월요일 09:00 KST, 월간은 2일 00:00 KST부터 새 재시도를
> 시작하지 않으며, WoL 뒤에도 SSH 연결이 실패했거나 타임아웃된 실행은 재시도하지 않는다. v0.27.0,
> 운영에서 회수 경로는 아직 검증 전) 범위로 한정된다.

## Stack

- Python 3.14 (표준 GIL 빌드, free-threaded 아님)
- FastAPI + uvicorn
- uv (패키지/가상환경 관리)
- APScheduler 3.x, SQLAlchemy(동기) + PyMySQL, prometheus-client

## Package Layout

```
src/analyzer/
├── common/         # 구조화 로깅, Trace ID 등 공통 유틸
├── data/           # DB 읽기 계층 + SPLIT/DIVIDEND 가격 조정 엔진(as-of point-in-time)
├── features/       # 기술적 지표(KBAR+ROC/MA/STD/RANK/CORR) + 수급 피처 + PRICE_DERIVED/FROZEN 분류 레지스트리
├── labels/         # 학습 레이블(타깃) 생성 — T+H as-of 가격 조정 기반 실현 수익률, 거래정지/가용범위 NaN 처리, purge gap
├── training/        # 모델 학습 코어 — 데이터셋 조립, walk-forward 검증, LightGBM+XGBoost 학습, Optuna 튜닝, 앙상블 스코어링, SHA-256 무결성 검증 모델 영속화(진입점: python -m analyzer.training.train) + 역사적 Walk-Forward 캠페인 평가/안정화 게이트/챔피언 선정(진입점: python -m analyzer.training.campaign, --n-trials 선택 인자, monthly-optuna-tuning cron 등록) + 운영자 수동 롤백 CLI(진입점: python -m analyzer.training.rollback --algorithm {lightgbm,xgboost})
├── inference/       # 자식 CLI 추론 진입점 — 매니페스트 해석·피처 조립·예측·등급 분류·INSERT·발행을 실제로 종단간 실행하는 오케스트레이션(진입점: python -m analyzer.inference --market {domestic,overseas})
├── orchestration/   # WoL 매직패킷 송신 + SSH 원격 디스패치(MySQL 터널) + SchedulerRegistry cron 확장 + 모델 정체(staleness) 감지 + Prometheus 계측 + 통합 실패 처리 경로(진입점: analyzer.orchestration.runner)
└── api/             # FastAPI 부모 프로세스 (/health, /metrics)
```

## Setup

```bash
uv sync
```

## Run

```bash
# 부모 프로세스 (FastAPI: /health, /metrics + 로거·컨슈머/스케줄러 배선)
uv run python -m analyzer.api.main

# 자식 CLI (완결형 추론 진입점 골격)
uv run python -m analyzer.inference --market domestic
```

## Test

```bash
uv run pytest                       # 전체 (통합 포함)
uv run pytest -m "not integration"  # 단위만 (pre-push와 동일)
uv run pytest -m integration        # 통합만
```

`@pytest.mark.integration`은 DB/Redis 등 외부 의존성이 필요한 테스트에 사용한다. 미등록 마커는
`--strict-markers`에 의해 차단된다.

## Quality Gates

```bash
uv run ruff check
uv run ruff format --check
uv run pyright
```

Git 훅 설치:

```bash
./scripts/install-hooks.sh
```

## Time Zone / Scheduling

모든 타임스탬프는 KST(Asia/Seoul) 기준이다. APScheduler 잡은 cron 트리거만 사용한다(TECHSPEC 공통 규칙).

## Docker

```bash
docker build -t aaa-analyzer:test .
```

비루트 UID 1005로 실행(collector UID 1004와 비충돌). read-only 파일시스템·`cap_drop: [ALL]` 호환.
