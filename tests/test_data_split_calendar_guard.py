"""국내 캘린더 코드 단일 정의 가드 (SPEC-ANALYZER-SPLITFIX-001 REQ-ASF-011, AC-ASF-009 (라)).

SPLIT 국내 판정은 캘린더 코드 문자열로 갈린다. 운영 경로가 국내용으로 넘기는
기본값이 단일 정의 밖 값으로 바뀌면 국내 수정이 조용히 꺼지므로 여기서 실패시킨다.
검사 대상은 소스에 적힌 기본값뿐이다 — 환경변수·CLI 인자 재정의는 검사하지 않는다.
"""

import ast
import inspect

import pytest

from analyzer.data.models import DOMESTIC_CALENDAR_CODES
from analyzer.inference import pipeline
from analyzer.orchestration import config as orchestration_config
from analyzer.training import boundaries_cli, campaign, gate, train


def _calendar_code_defaults(module) -> list[object]:
    """모듈 소스에서 `add_argument("--calendar-code", default=...)`의 기본값을 모은다."""
    defaults: list[object] = []
    for node in ast.walk(ast.parse(inspect.getsource(module))):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        first = node.args[0]
        if not isinstance(first, ast.Constant) or first.value != "--calendar-code":
            continue
        for keyword in node.keywords:
            if keyword.arg == "default":
                defaults.append(ast.literal_eval(keyword.value))
    return defaults


def test_inference_domestic_calendar_code_is_domestic():
    assert pipeline.MARKET_CALENDAR_CODE["domestic"] in DOMESTIC_CALENDAR_CODES


def test_orchestration_default_calendar_code_is_domestic():
    assert orchestration_config._DEFAULT_CALENDAR_CODE in DOMESTIC_CALENDAR_CODES


@pytest.mark.parametrize(
    "module",
    [train, campaign, gate, boundaries_cli],
    ids=["train", "campaign", "gate", "boundaries_cli"],
)
def test_training_cli_default_calendar_code_is_domestic(module):
    defaults = _calendar_code_defaults(module)

    assert len(defaults) == 1
    assert defaults[0] in DOMESTIC_CALENDAR_CODES
