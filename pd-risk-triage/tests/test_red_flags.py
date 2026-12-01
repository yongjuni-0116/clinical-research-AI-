"""Run with: python -m pytest tests/"""
import pytest

from src.labels import RiskLevel
from src.red_flags import check

CASES = [
    ("투석액이 오늘 아침부터 뿌옇게 나와요", RiskLevel.HIGHEST),
    ("배가 아프고 열이 나요", RiskLevel.HIGHEST),
    ("숨이 차요", RiskLevel.HIGHEST),
    ("피가 계속 멈추지 않아요", RiskLevel.HIGHEST),
    ("출구부에 고름이 나와요", RiskLevel.HIGH),
    ("줄이 빠진 것 같아요", RiskLevel.HIGH),
    ("물이 안 빠지고 다리가 부었어요", RiskLevel.HIGH),
    # Clear negation does not trigger; the model decides these.
    ("배가 아파요. 열은 없어요", RiskLevel.NO_RISK),
    ("발열 없음, 복통 없음", RiskLevel.NO_RISK),
    ("투석액 혼탁은 없어요", RiskLevel.NO_RISK),
    ("다음 외래 예약이 언제인가요?", RiskLevel.NO_RISK),
]


@pytest.mark.parametrize("message,expected", CASES)
def test_rule_level(message, expected):
    assert check(message).min_level == expected
