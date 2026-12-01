"""Rule-based safety net.

Rules can only RAISE the final level, never lower it, so an emergency the
model misses is still caught. Patterns are deliberately broad: connecting a
patient one level too high is safer than missing them.

The phrase lists are a starting draft and must be reviewed by the clinical team.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .labels import RiskLevel

# Text right after a match that clearly negates it ("열은 없어요", "복통 없음").
# Anything less clear is treated as positive (escalate when unsure).
_NEGATION_AFTER = re.compile(r"^\s*(은|는|이|가|도)?\s*(없|전혀\s*없|아니|안\s*(나|났|있))")
_CLAUSE_SPLIT = re.compile(r"[.!?\n,;]|그리고|근데|그런데|하지만")


def _p(*patterns: str) -> list[re.Pattern]:
    return [re.compile(p) for p in patterns]


CLOUDY = _p(r"뿌옇|뿌얘|뿌연|혼탁|탁하|탁해|탁한|우유\s*같|흐리멍|흐려졌")
ABDOMINAL_PAIN = _p(r"복통", r"배\s*(가|가\s*너무|가\s*좀)?\s*(아프|아파|아픈|쑤시|쑤셔|당기)", r"배\s*통증")
FEVER = _p(r"발열", r"오한", r"으슬", r"열\s*(이|도)?\s*(나|났|있|올라)", r"3[89](\.\d)?\s*도", r"40\s*도")
RESPIRATORY_OR_CONSCIOUSNESS = _p(
    r"숨\s*(이|쉬기)?\s*(차|가빠|막히|힘들)", r"호흡\s*곤란",
    r"정신\s*(이)?\s*(없|흐리|혼미|가물)", r"의식", r"쓰러",
)
EXIT_SITE_PUS = _p(r"고름", r"진물", r"누런\s*(분비물|게)")
BLEEDING = _p(r"출혈", r"피\s*(가)?\s*(나|났|흘|묻어)")
PERSISTENT_BLEEDING = _p(r"(피|출혈).{0,10}(멈추지\s*않|안\s*멈|계속)")
CATHETER_DAMAGE = _p(r"(줄|관|카테터|도관|튜브).{0,8}(빠졌|빠진|빠져|빠질|찢|새|구멍|끊|부러)")
DRAINAGE_FAILURE = _p(r"(물|배액|투석액).{0,6}(안\s*빠|빠지지\s*않|안\s*나와|안\s*나오)")
FLUID_OVERLOAD = _p(r"붓|부종|부었", r"(체중|몸무게).{0,6}(늘|증가|불었)")


@dataclass
class RedFlagResult:
    min_level: RiskLevel = RiskLevel.NO_RISK
    triggered: list[str] = field(default_factory=list)

    def raise_to(self, level: RiskLevel, name: str) -> None:
        self.triggered.append(name)
        self.min_level = max(self.min_level, level)


def _found(text: str, patterns: list[re.Pattern]) -> bool:
    for clause in _CLAUSE_SPLIT.split(text):
        for pat in patterns:
            for m in pat.finditer(clause):
                if not _NEGATION_AFTER.match(clause[m.end():m.end() + 10]):
                    return True
    return False


def check(message: str) -> RedFlagResult:
    text = message.replace("\u200b", "")
    r = RedFlagResult()

    if _found(text, CLOUDY):
        r.raise_to(RiskLevel.HIGHEST, "투석액 혼탁")
    pain, fever = _found(text, ABDOMINAL_PAIN), _found(text, FEVER)
    if pain and fever:
        r.raise_to(RiskLevel.HIGHEST, "복통 + 발열")
    if _found(text, RESPIRATORY_OR_CONSCIOUSNESS):
        r.raise_to(RiskLevel.HIGHEST, "호흡·의식 이상")
    if _found(text, PERSISTENT_BLEEDING):
        r.raise_to(RiskLevel.HIGHEST, "지속 출혈")
    if _found(text, EXIT_SITE_PUS):
        r.raise_to(RiskLevel.HIGH, "출구부 고름·진물")
    if _found(text, BLEEDING):
        r.raise_to(RiskLevel.HIGH, "출구부 출혈")
    if _found(text, CATHETER_DAMAGE):
        r.raise_to(RiskLevel.HIGH, "카테터 손상·탈출")
    if _found(text, DRAINAGE_FAILURE) and _found(text, FLUID_OVERLOAD):
        r.raise_to(RiskLevel.HIGH, "배액 불량 + 체중·부종 증가")
    return r
