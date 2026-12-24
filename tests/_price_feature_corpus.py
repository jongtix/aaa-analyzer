"""가격 의존 피처 동등성 말뭉치와 기준 구현 (SPEC-ANALYZER-INFER-003 acceptance.md §B).

- `legacy_features()`: 기존 계산 — 가격마다 마지막 행 종가를 바꾸고
  `compute_technical_features()`를 전체 이력에 다시 적용한다.
- `exact_rolling_features()`: 정확한 값 — 마지막 창을 유리수로 계산한 MA/STD/CORR.
  정의되지 않는 자리(spec.md §4)는 `None`이다.

데이터 생성식과 시드(0~4)는 acceptance.md §B에 고정돼 있다. 실패를 피하려고 시드나
생성식을 바꾸지 않는다.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import cache

import numpy as np
import pandas as pd

from analyzer.features.classification import WINDOWS
from analyzer.features.technical import compute_technical_features
from analyzer.inference.sweep import build_price_grid

EXACT_MATCH_COLUMNS = (
    "KMID",
    "KLEN",
    "KUP",
    "KLOW",
    "KSFT",
    *(f"{stat}_{window}" for window in WINDOWS for stat in ("ROC", "RANK")),
)
ROLLING_COLUMNS = tuple(f"{stat}_{window}" for window in WINDOWS for stat in ("MA", "STD", "CORR"))
PRICE_FEATURE_COLUMNS = (*EXACT_MATCH_COLUMNS, *ROLLING_COLUMNS)

SEEDS = range(5)
LONG_ROWS = 10_000
OVERSEAS_ROWS = 4_800


@dataclass(frozen=True, slots=True)
class Case:
    """말뭉치 사례 하나 — `bundle`이 기존 계산과의 비교를 합격 기준으로 쓸지 정한다."""

    bundle: str
    name: str
    seed: int

    @property
    def compares_with_legacy(self) -> bool:
        return self.bundle in ("general", "short")

    def __str__(self) -> str:
        return f"{self.bundle}-{self.name}-s{self.seed}"


_CASE_NAMES: dict[str, tuple[str, ...]] = {
    "general": (
        "walk_5000",
        "walk_50000",
        "walk_500000",
        "revert_5000",
        "revert_50000",
        "revert_500000",
        "overseas_38",
        "low_price_heavy_volume",
    ),
    "short": ("rows_30", "rows_60", "rows_61"),
    "halt": ("halt_60", "halt_60_zero_ohl", "halt_20", "resumed_3_days", "last_row_only"),
    "special": ("nan_close", "constant_volume", "tied_closes"),
    "extreme": ("past_price_x10000", "past_volume_1e13"),
}
CASES = tuple(
    Case(bundle, name, seed)
    for bundle, names in _CASE_NAMES.items()
    for name in names
    for seed in SEEDS
)


def _build_frame(
    seed: int,
    *,
    rows: int = LONG_ROWS,
    last_close: float = 50_000.0,
    mean_reverting: bool = False,
    decimals: int = 0,
    volume_range: tuple[int, int] = (10_000, 1_000_000),
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    shocks = rng.normal(0.0, 0.02, rows)
    if mean_reverting:
        log_price = np.empty(rows)
        level = 0.0
        for i, shock in enumerate(shocks):
            level = 0.99 * level + shock
            log_price[i] = level
    else:
        log_price = np.cumsum(shocks)
    close = np.round(np.exp(log_price - log_price[-1]) * last_close, decimals)
    volume = rng.integers(volume_range[0], volume_range[1], size=rows, endpoint=True)
    open_price = close * (1.0 + rng.normal(0.0, 0.005, rows))
    return pd.DataFrame(
        {
            "trade_date": np.arange(rows),
            "open_price": open_price,
            "high_price": np.maximum(open_price, close) * 1.01,
            "low_price": np.minimum(open_price, close) * 0.99,
            "close_price": close,
            "volume": volume,
        }
    )


def _halt(frame: pd.DataFrame, start: int, stop: int, *, zero_ohl: bool = False) -> pd.DataFrame:
    """`[start, stop)` 행을 거래정지로 바꾼다 — 가격은 직전 종가로 고정, 거래량 0."""
    halted = frame.copy()
    price = float(frame["close_price"].to_numpy()[start - 1])
    rows = halted.index[start:stop]
    halted.loc[rows, "close_price"] = price
    halted.loc[rows, ["open_price", "high_price", "low_price"]] = 0.0 if zero_ohl else price
    halted.loc[rows, "volume"] = 0
    return halted


@cache
def frame_of(case: Case) -> pd.DataFrame:
    """사례의 시세 이력. 캐시된 객체이므로 호출자가 변경하면 안 된다."""
    seed, name = case.seed, case.name
    generator, _, tail = name.partition("_")
    if generator in ("walk", "revert"):
        return _build_frame(seed, last_close=float(tail), mean_reverting=generator == "revert")
    if case.bundle == "short":
        return _build_frame(seed, rows=int(tail))
    if name == "overseas_38":
        return _build_frame(seed, rows=OVERSEAS_ROWS, last_close=38.0, decimals=2)
    if name == "low_price_heavy_volume":
        return _build_frame(seed, last_close=800.0, volume_range=(10_000_000, 1_000_000_000))

    frame = _build_frame(seed)
    n = len(frame)
    if name == "halt_60":
        return _halt(frame, n - 60, n)
    if name == "halt_60_zero_ohl":
        return _halt(frame, n - 60, n, zero_ohl=True)
    if name == "halt_20":
        return _halt(frame, n - 20, n)
    if name == "resumed_3_days":
        return _halt(frame, n - 63, n - 3)
    if name == "last_row_only":
        return _halt(frame, n - 61, n - 1)

    last = float(frame["close_price"].to_numpy()[-1])
    if name == "nan_close":
        # 5일 창 밖·10일 창 안 — 같은 사례에서 유효한 창과 NaN 창, NaN ROC_5를 함께 본다.
        frame.loc[n - 6, "close_price"] = np.nan
    elif name == "constant_volume":
        frame.loc[n - 60 :, "volume"] = 123_456
    elif name == "tied_closes":
        grid = build_price_grid(last, "domestic")
        for offset, grid_index in ((3, 60), (8, 60), (15, 70), (40, 50)):
            frame.loc[n - 1 - offset, "close_price"] = grid[grid_index]
    elif name == "past_price_x10000":
        price_columns = ["open_price", "high_price", "low_price", "close_price"]
        frame.loc[3_000:4_999, price_columns] *= 10_000.0
    elif name == "past_volume_1e13":
        frame.loc[3_000:4_999, "volume"] = 10**13
    else:
        raise ValueError(f"알 수 없는 사례: {case}")
    return frame


def grid_of(case: Case) -> np.ndarray:
    """전일 종가 ±30%, 0.5% 간격 121점."""
    return build_price_grid(float(frame_of(case)["close_price"].to_numpy()[-1]), "domestic")


def legacy_features(frame: pd.DataFrame, prices: np.ndarray) -> pd.DataFrame:
    """기존 계산 — 가격마다 전체 이력을 다시 계산하고 마지막 행을 취한다."""
    close_index = frame.columns.get_loc("close_price")
    rows: list[pd.DataFrame] = []
    for price in prices:
        virtual = frame.copy()
        virtual.iloc[-1, close_index] = float(price)
        rows.append(compute_technical_features(virtual).tail(1))
    return pd.concat(rows, ignore_index=True).loc[:, list(PRICE_FEATURE_COLUMNS)]


def _compute_legacy_grid(case: Case) -> pd.DataFrame:
    return legacy_features(frame_of(case), grid_of(case))


@cache
def _legacy_grids() -> dict[Case, pd.DataFrame]:
    # 말뭉치 전체의 기존 계산은 직렬로 CPU 약 80초라 pre-push 90초 제한을 넘긴다.
    with ProcessPoolExecutor() as pool:
        return dict(zip(CASES, pool.map(_compute_legacy_grid, CASES), strict=True))


def legacy_grid_features(case: Case) -> pd.DataFrame:
    """격자 121점의 기존 계산. 첫 호출에서 말뭉치 전체를 병렬로 계산해 캐시한다."""
    return _legacy_grids()[case]


def _sqrt(value: Fraction) -> Decimal:
    return (Decimal(value.numerator) / Decimal(value.denominator)).sqrt()


def exact_rolling_features(
    frame: pd.DataFrame, prices: np.ndarray
) -> dict[str, list[Decimal | None]]:
    """MA/STD/CORR의 정확한 값(유효숫자 50자리). 정의되지 않으면 `None`."""
    closes = frame["close_price"].to_numpy(dtype=float).tolist()
    volumes = frame["volume"].to_numpy(dtype=float).tolist()
    result: dict[str, list[Decimal | None]] = {name: [] for name in ROLLING_COLUMNS}
    with localcontext() as context:
        context.prec = 50
        for window in WINDOWS:
            past = closes[-window:-1]
            if len(closes) < window or any(np.isnan(past)):
                for stat in ("MA", "STD", "CORR"):
                    result[f"{stat}_{window}"] = [None] * len(prices)
                continue
            x_past = [Fraction(value) for value in past]
            y = [Fraction(value) for value in volumes[-window:]]
            sum_x, sum_xx = sum(x_past), sum(v * v for v in x_past)
            sum_xy = sum(a * b for a, b in zip(x_past, y[:-1], strict=True))
            sum_y = sum(y)
            syy = sum(v * v for v in y) - Fraction(sum_y * sum_y, window)
            for price in prices.tolist():
                x = Fraction(price)
                total = sum_x + x
                sxx = sum_xx + x * x - total * total / window
                sxy = sum_xy + x * y[-1] - total * sum_y / window
                mean = total / window / x - 1
                result[f"MA_{window}"].append(Decimal(mean.numerator) / Decimal(mean.denominator))
                result[f"STD_{window}"].append(_sqrt(sxx / (window - 1)) / Decimal(price))
                result[f"CORR_{window}"].append(
                    None
                    if sxx == 0 or syy == 0
                    else Decimal(sxy.numerator) / Decimal(sxy.denominator) / _sqrt(sxx * syy)
                )
    return result


@cache
def exact_grid_features(case: Case) -> dict[str, list[Decimal | None]]:
    return exact_rolling_features(frame_of(case), grid_of(case))


def max_error_from_exact(values: np.ndarray, exact: list[Decimal | None]) -> float:
    """정확한 값과의 최대 절대 오차. 둘 중 하나라도 정의되지 않은 자리는 건너뛴다."""
    with localcontext() as context:
        context.prec = 50
        errors = [
            abs(Decimal(value) - expected)
            for value, expected in zip(values.tolist(), exact, strict=True)
            if expected is not None and np.isfinite(value)
        ]
    return float(max(errors, default=Decimal(0)))
