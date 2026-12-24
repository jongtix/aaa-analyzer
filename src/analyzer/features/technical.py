"""가격·거래량 파생 기술적 지표 피처(pandas만 사용, REQ-AF-020).

SPEC-ANALYZER-FEATURE-001 REQ-AF-021~024(M2): KBAR 비율 5종(open_price
정규화) + `WINDOWS`(classification.py 공유 상수)의 각 윈도에 대한
ROC/MA/STD/RANK/CORR 5개 계열 = 25개 기술적 피처를 계산한다.

입력은 `adjust_prices()`(DATA-001 `adjustment.py`)의 출력 스키마
(`open_price`/`high_price`/`low_price`/`close_price`/`volume`)를 그대로
소비한다. 원본 컬럼(`trade_date` 등)을 보존한 채 신규 피처 컬럼만 추가해
반환하는 순수 함수다(REQ-AF-061).

`min_periods`를 재정의하지 않는다 — pandas rolling 기본값(`min_periods=w`)이
관측치 부족 시 자동으로 NaN을 반환하므로 REQ-AF-024(NaN 전파, 0/전방채움
금지)를 별도 로직 없이 자연히 충족한다(plan.md §B 리스크 4).

`CORR_{window}`(종가-거래량 롤링 피어슨 상관계수)는 거래정지(volume=0) 구간이
롤링 윈도우에 포함되면 종가·거래량 분산이 0에 수렴해 pandas가 0/0을 NaN이
아니라 `inf`/`-inf`로 반환한다(실측: 035900 2007-08-08 CORR_10=-inf,
supply_demand.py REQ-AF-032와 동일한 종류의 pandas 0-나눗셈 위험). NaN이
아닌 `inf`/`-inf`는 REQ-AF-024가 요구하는 결측 표현이 아니므로 명시적으로
NaN 치환한다.

가격 밴드 스윕은 마지막 행 종가만 바꾼 여러 가상 가격의 피처가 필요하다.
`compute_price_dependent_features()`(SPEC-ANALYZER-INFER-003)가 같은 25개
피처를 마지막 창만으로 한 번에 계산한다. 정의가 두 곳에 있으므로 한쪽을 바꾸면
다른 쪽도 함께 바꿔야 한다.
"""

import numpy as np
import pandas as pd

from analyzer.features.classification import WINDOWS


def compute_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    """`adjust_prices()` 출력을 입력으로 받아 25개 기술적 피처를 추가해 반환한다."""
    result = df.copy()

    open_price = df["open_price"]
    high_price = df["high_price"]
    low_price = df["low_price"]
    close_price = df["close_price"]
    volume = df["volume"]

    body_high = pd.concat([open_price, close_price], axis=1).max(axis=1)
    body_low = pd.concat([open_price, close_price], axis=1).min(axis=1)

    result["KMID"] = (close_price - open_price) / open_price
    result["KLEN"] = (high_price - low_price) / open_price
    result["KUP"] = (high_price - body_high) / open_price
    result["KLOW"] = (body_low - low_price) / open_price
    result["KSFT"] = (2 * close_price - high_price - low_price) / open_price

    for window in WINDOWS:
        result[f"ROC_{window}"] = close_price / close_price.shift(window) - 1
        rolling_close = close_price.rolling(window=window)
        result[f"MA_{window}"] = rolling_close.mean() / close_price - 1
        result[f"STD_{window}"] = rolling_close.std() / close_price
        result[f"RANK_{window}"] = rolling_close.rank(pct=True)
        corr = close_price.rolling(window=window).corr(volume)
        result[f"CORR_{window}"] = corr.replace([float("inf"), float("-inf")], float("nan"))

    return result


# @MX:NOTE: [AUTO] `compute_technical_features()`와 같은 25개 피처의 두 번째 정의다 — 열 집합과
# 값의 일치는 tests/test_features_technical.py의 동등성 말뭉치가 지킨다. pandas rolling을 쓰지
# 않는 이유는 증분 계산의 반올림 잔차가 창 밖 이력에서 넘어오고, 가격마다 전체 이력을 다시
# 돌아야 하기 때문이다(SPEC-ANALYZER-INFER-003 spec.md §4).
def compute_price_dependent_features(adjusted: pd.DataFrame, prices: np.ndarray) -> pd.DataFrame:
    """`adjusted`의 마지막 행 종가를 `prices` 각각으로 바꿨을 때의 기술적 피처를 계산한다.

    반환값은 가격마다 1행, 열은 `compute_technical_features()`가 추가하는 25개와 같은
    이름·순서다. 시가·고가·저가·거래량은 마지막 행 값을 그대로 쓴다. 과거 구간은 창마다
    한 번만 요약하고 가격은 원소별 연산으로만 더하므로, 어떤 가격의 값도 함께 계산한 다른
    가격의 개수나 순서에 따라 달라지지 않는다.

    행이 창보다 적거나 창 안에 NaN이 있으면 MA/STD/RANK/CORR는 NaN이다. CORR는 창 안의
    종가 또는 거래량이 모두 같을 때도 NaN이다.
    """
    price = np.asarray(prices, dtype=float)
    closes = adjusted["close_price"].to_numpy(dtype=float)
    volumes = adjusted["volume"].to_numpy(dtype=float)
    open_price, high_price, low_price = (
        adjusted[name].to_numpy(dtype=float)[-1]
        for name in ("open_price", "high_price", "low_price")
    )
    n_rows = len(closes)
    undefined = np.full(len(price), np.nan)
    features: dict[str, np.ndarray] = {}

    # 0으로 나눈 결과(inf/NaN)는 pandas와 같은 값이 되도록 그대로 두고 경고만 끈다.
    with np.errstate(divide="ignore", invalid="ignore"):
        # 학습 측 `max(axis=1)`/`min(axis=1)`은 NaN을 건너뛰므로 fmax/fmin이 같은 의미다.
        features["KMID"] = (price - open_price) / open_price
        features["KLEN"] = np.full(len(price), (high_price - low_price) / open_price)
        features["KUP"] = (high_price - np.fmax(open_price, price)) / open_price
        features["KLOW"] = (np.fmin(open_price, price) - low_price) / open_price
        features["KSFT"] = (2 * price - high_price - low_price) / open_price

        for window in WINDOWS:
            features[f"ROC_{window}"] = (
                price / closes[-1 - window] - 1 if n_rows > window else undefined
            )
            if n_rows < window:
                for stat in ("MA", "STD", "RANK", "CORR"):
                    features[f"{stat}_{window}"] = undefined
                continue

            past = closes[-window:-1]
            window_volumes = volumes[-window:]
            # 가격 수준이 변동 폭보다 훨씬 커도 자릿수를 잃지 않게 창 안의 값을 기준으로 옮긴다.
            shifted_past = past - past[0]
            shifted_price = price - past[0]
            shifted_volumes = window_volumes - window_volumes[0]
            past_mean = shifted_past.mean()
            past_volume_mean = shifted_volumes[:-1].mean()
            past_deviation = shifted_past - past_mean
            # 과거 window-1개의 편차 제곱합·곱합에 마지막 관측치 하나를 더하는 갱신식.
            weight = (window - 1) / window
            price_deviation = shifted_price - past_mean
            close_squares = (past_deviation**2).sum() + weight * price_deviation * price_deviation
            cross_products = (past_deviation * (shifted_volumes[:-1] - past_volume_mean)).sum() + (
                weight * price_deviation * (shifted_volumes[-1] - past_volume_mean)
            )
            volume_squares = ((shifted_volumes - shifted_volumes.mean()) ** 2).sum()

            features[f"MA_{window}"] = (past.sum() + price) / window / price - 1
            features[f"STD_{window}"] = np.sqrt(close_squares / (window - 1)) / price

            # 동점 평균 순위: 작은 값의 수 + (자신을 포함한 동점 수 + 1) / 2.
            smaller = (past[:, np.newaxis] < price).sum(axis=0)
            tied = (past[:, np.newaxis] == price).sum(axis=0) + 1
            rank = (smaller + (tied + 1) / 2) / window
            # NaN과의 비교는 거짓이라 순위가 값으로 나온다 — 창에 NaN이 있으면 직접 지운다.
            features[f"RANK_{window}"] = undefined if np.isnan(past).any() else rank

            # 분산이 0인지가 아니라 값이 모두 같은지로 판정한다.
            constant = (window_volumes == window_volumes[0]).all() | (
                (past == past[0]).all() & (price == past[0])
            )
            correlation = cross_products / np.sqrt(close_squares * volume_squares)
            features[f"CORR_{window}"] = np.where(constant, np.nan, correlation)

    return pd.DataFrame(features)
