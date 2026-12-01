"""Five ordered risk levels and the action each one triggers."""
from __future__ import annotations

from enum import IntEnum


class RiskLevel(IntEnum):
    NO_RISK = 0   # question unrelated to clinical risk
    MILD = 1      # in-app education video + note
    MODERATE = 2  # visit a nearby clinic soon
    HIGH = 3      # outpatient nurse next morning + nearby clinic visit
    HIGHEST = 4   # connect to the outpatient team by phone now


NUM_LEVELS = len(RiskLevel)

ACTIONS = {
    RiskLevel.HIGHEST: "즉시 외래 의료진과 전화 연결",
    RiskLevel.HIGH: "다음 날 아침 외래 간호사 연결 및 주변 의원 방문",
    RiskLevel.MODERATE: "빠른 시일 내 주변 의원 방문",
    RiskLevel.MILD: "앱 내 교육 동영상 시청 및 메모",
    RiskLevel.NO_RISK: "위험성과 관련 없는 질문으로 처리",
}
