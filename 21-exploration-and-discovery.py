"""
21. Exploration and Discovery 패턴

지금까지의 패턴은 대부분 "답이 어딘가에 있고, 그것을 잘 찾아오는" 문제였다.
탐색과 발견(Exploration and Discovery)은 답이 아직 아무도 모르는 곳에 있을 때,
에이전트가 스스로 가설을 세우고 실험하고 배우면서 "새로운 것"을 찾아내도록 하는 패턴이다.

    가설 생성 (Generation)      : 넓은 탐색 공간에서 시험해 볼 가설 후보를 만든다.
    검토 (Reflection · Proximity): 제약을 어기는 가설과 이미 해 본 · 서로 겹치는 가설을 걸러낸다.
    순위 (Ranking · Tournament) : 판정자 LLM 이 가설 둘씩 맞붙여 더 유망한 쪽을 고르고, Elo 점수로 순위를 매긴다.
                                  실험은 비싸므로, 싼 토론으로 먼저 추리고 상위 가설만 실험한다.
    탐색 vs 활용 (Exploration vs Exploitation) :
                                  실험 슬롯 대부분은 순위 상위(활용)에 쓰고, 일부는 "통념이 낮게 보지만 아무도 안 해 본"
                                  가설(탐색)에 쓴다. 활용만 하면 판정자의 선입견 밖으로 나가지 못한다.
    진화 (Evolution)            : 결과가 좋거나 예상을 크게 벗어난 가설을 조금씩 바꿔 다음 후보를 만든다.
    메타 리뷰 (Meta-review)     : 예측과 실험 결과의 차이(놀라움)에서 새 지식을 뽑아, 다음 라운드의 판정자에게 알려 준다.

이 예제는 "가상 실험실에서 전해질 조합(온도 · 첨가제 · 농도)을 탐색해 수명 점수가 가장 높은 조합을 찾는 연구 에이전트"다.
판정자 LLM 은 "베타 첨가제가 최고"라는 통념을 갖고 있지만, 실제(숨겨진 정답)로는 감마 첨가제 + 고농도 조합이 가장 좋다.
(조합 · 수치는 모두 학습용으로 지어낸 것이다.)

흐름:
    M1. 연구 목표 입력 (수명 점수 TARGET_SCORE 이상인 조합 찾기)
      → [탐색 그래프] D1. generate     : 1라운드는 넓게 브레인스토밍, 이후는 좋은 · 놀라운 결과를 변형(진화) + 미시도 영역 1개
                    → D2. review       : 제약 위반(안전 규칙) 제거 · 이미 실험한 가설과 중복 제거 (Reflection · Proximity)
                    → D3. rank         : 판정자 LLM 이 후보를 1:1 로 비교 → Elo 토너먼트 순위
                    → D4. experiment   : 상위 가설(활용) + 가장 새로운 가설(탐색)만 실험 도구로 측정
                    → D5. meta_review  : 예측 vs 실측 비교 → 놀라운 결과에서 지식 추출 → 판정자에게 전달
                           ├─ 목표 미달 & 라운드 남음 → D1 (다음 라운드)
                           └─ 목표 달성 / 최대 라운드 → 연구 보고서
      → M2. 연구 보고서: 최고 조합, 실험 기록, 새로 배운 지식, 실험한 비율

왜 쓰는가:
    - 탐색 공간이 크면 모든 경우를 실험할 수 없다. 싼 단계(토론 · 순위)로 걸러 비싼 단계(실험)를 아낀다.
    - LLM 판정자에게도 학습 데이터에서 온 선입견이 있다. 일부 자원을 탐색에 쓰지 않으면 선입견 밖의 발견은 없다.
    - "예상과 다른 결과"가 가장 값진 정보다. 메타 리뷰가 이를 지식으로 바꿔야 다음 라운드가 똑똑해진다.

다른 패턴과의 차이:
    - 17. Reasoning Techniques 의 딥 리서치는 "이미 있는 자료"를 찾아 답한다. 여기서는 실험으로 "새 데이터"를 만든다.
    - 09. Learning and Adaptation 은 피드백으로 행동을 고친다. 여기서는 그 학습을 가설 생성 · 선택 전략에 쓴다.
    - 20. Prioritization 이 정해진 기준으로 순위를 매긴다면, 여기의 순위는 실험 결과로 계속 바뀌는 "믿음"이다.

원래 스케치와의 대응:
    - 원래 파일은 비어 있었다. 책 21장이 소개하는 Google Co-Scientist 의 에이전트 구성을 바탕으로 새로 작성했다.
        Generation 에이전트              → D1. generate (1라운드 생성)
        Evolution 에이전트               → D1. generate (2라운드부터 상위 · 놀라운 가설 변형)
        Reflection · Proximity 에이전트  → D2. review
        Ranking 에이전트 (Elo 토너먼트)  → D3. rank
        Meta-review 에이전트             → D5. meta_review
      Co-Scientist 는 실험을 사람 연구자에게 맡기지만, 여기서는 가상 실험실 도구(D4)로 바로 측정한다.
    - 같은 장의 Agent Laboratory(문헌 조사 → 실험 → 보고서 작성을 역할별 에이전트가 나눠 맡는 구조)와도
      "가설 → 실험 → 정리"의 큰 흐름이 같다.
    - 실제 서비스에서는 Fake 모델 자리에 실제 LLM 을, 가상 실험실 자리에 시뮬레이터 · 실험 자동화 장비 API 를 넣으면 된다.

학습용이므로 실제 API 대신 Fake 모델과 가상 실험실을 사용한다.
    `python 21-exploration-and-discovery.py --demo` : 같은 예산(라운드당 실험 3개)으로 두 전략을 비교한다.
        1) 활용만 (탐색 슬롯 0) : 판정자의 통념(베타)만 따라가다 77점 근처에서 멈춘다.
        2) 탐색 + 활용 (탐색 슬롯 1) : 1라운드 탐색 슬롯이 감마 조합에서 예측보다 +30 높은 "놀라운" 결과를 얻고,
                                      메타 리뷰가 이를 지식으로 만들어 2라운드에 93점 조합을 발견한다.
    `python 21-exploration-and-discovery.py` : 탐색 슬롯 수를 입력해 직접 연구를 실행해 본다.
        - 3 을 넣으면(탐색만) 감마 조합을 발견은 하지만, 배운 지식을 활용하는 실험을 하지 않아 88점에서 멈춘다.
          활용만 해도, 탐색만 해도 안 된다. 둘 사이의 균형이 이 패턴의 핵심이다.
"""
import json
import operator
import sys
from itertools import combinations
from typing import Annotated, Any, TypedDict

from langchain_core.language_models.chat_models import SimpleChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END


# ---------------------------------------------------------------------------
# 1. 설정 · 상수
# ---------------------------------------------------------------------------
RESEARCH_GOAL = "가상 전해질의 수명 점수가 90 이상인 온도 · 첨가제 · 농도 조합을 찾는다."
TARGET_SCORE = 90
MAX_ROUNDS = 3
EXPERIMENTS_PER_ROUND = 3     # 라운드당 실험 예산 (실험은 비싸다)
MAX_CANDIDATES = 6            # 라운드당 생성할 최대 후보 수

# 탐색 공간: 3 × 4 × 4 = 48 개 조합
SEARCH_SPACE = {
    "temp": [25, 40, 60],                          # 온도(℃)
    "additive": ["없음", "알파", "베타", "감마"],    # 첨가제
    "conc": [0.5, 1.0, 1.5, 2.0],                  # 농도(M)
}
FACTOR_LABELS = {"temp": "온도", "additive": "첨가제", "conc": "농도"}

# 안전 규칙 (D2 검토에서 사용): 고온 + 최고 농도는 실험하지 않는다.
def violates_safety(hypothesis: dict) -> bool:
    return hypothesis["temp"] == 60 and hypothesis["conc"] == 2.0


# Elo 토너먼트 설정
ELO_INITIAL = 1200
ELO_K = 32

# 메타 리뷰: 실측이 예측보다 이만큼 이상 다르면 "놀라운 결과"로 보고 지식으로 남긴다.
SURPRISE_THRESHOLD = 10

# 판정자 LLM 의 통념(사전 믿음). 실제 LLM 이라면 학습 데이터에서 온 선입견이다.
JUDGE_PRIOR = {
    "base": 50,
    "temp": {25: 8, 40: 4, 60: -10},
    "additive": {"없음": 0, "알파": 6, "베타": 12, "감마": 2},
    "conc": {0.5: -4, 1.0: 6, 1.5: 2, 2.0: -3},
}

# 가상 실험실의 숨겨진 정답. 에이전트는 실험(D4)으로만 이 값을 볼 수 있다.
HIDDEN_TRUTH = {
    "base": 50,
    "temp": {25: 10, 40: 5, 60: -15},
    "additive": {"없음": 0, "알파": 8, "베타": 12, "감마": 5},
    "conc": {0.5: -5, 1.0: 5, 1.5: 3, 2.0: -2},
    "synergy": {"additive": "감마", "min_conc": 1.5, "bonus": 25},   # 통념에 없는 상호작용 효과
}

# 1라운드 브레인스토밍 결과 (실제로는 생성 LLM 이 목표와 탐색 공간을 보고 만든다)
FAKE_BRAINSTORM = [
    {"temp": 25, "additive": "베타", "conc": 1.0},
    {"temp": 40, "additive": "알파", "conc": 1.0},
    {"temp": 25, "additive": "없음", "conc": 1.0},
    {"temp": 40, "additive": "감마", "conc": 1.5},
    {"temp": 60, "additive": "베타", "conc": 2.0},    # 안전 규칙 위반 → 검토에서 제거
    {"temp": 40, "additive": "베타", "conc": 1.5},
    {"temp": 25, "additive": "베타", "conc": 1.0},    # 첫 번째와 중복 → 검토에서 제거
]

GENERATOR_SYSTEM_PROMPT = """당신은 연구 가설 생성 에이전트입니다.
[연구 목표] 를 이루기 위해 [탐색 공간] 안에서 실험할 가설을 최대 {max_candidates}개 제안하세요.
1라운드에는 공간을 넓게 덮도록 다양하게 제안하세요.
2라운드부터는 [상위 결과] 와 [놀라운 결과] 를 한 요소씩 바꾼 변형을 먼저 제안하고, 아직 안 해 본 영역도 하나 넣으세요.
반드시 JSON 으로만 답하세요: {{"hypotheses": [{{"temp": 25, "additive": "...", "conc": 1.0, "origin": "제안 이유"}}]}}"""

JUDGE_SYSTEM_PROMPT = """당신은 연구 가설을 평가하는 판정자입니다.
두 가설 A 와 B 중 [연구 목표] 에 더 유망한 쪽을 고르세요. [학습된 지식] 이 있으면 당신의 통념보다 우선하세요.
반드시 JSON 으로만 답하세요: {{"winner": "A 또는 B", "reason": "한 문장"}}"""


# ---------------------------------------------------------------------------
# 2. 상태(State) 정의
# ---------------------------------------------------------------------------
class ResearchState(TypedDict):
    goal: str
    exploration_slots: int                                # 라운드당 탐색에 쓰는 실험 수
    round: int                                            # 현재 라운드
    next_id: int                                          # 다음 가설 번호
    candidates: list[dict]                                # D1 이 만든 후보
    reviewed: list[dict]                                  # D2 를 통과한 후보
    ranked: list[dict]                                    # D3 의 Elo 순위
    experiments: Annotated[list[dict], operator.add]      # 지금까지의 실험 기록 (누적)
    knowledge: Annotated[list[dict], operator.add]        # 메타 리뷰가 배운 지식 (누적)
    done: bool                                            # 연구 종료 여부


# ---------------------------------------------------------------------------
# 3. 가상 실험실 (도구)
# ---------------------------------------------------------------------------
def run_experiment(hypothesis: dict) -> int:
    """가상 실험실에서 조합의 수명 점수를 측정한다. 숨겨진 정답(HIDDEN_TRUTH)에 따라 결정된다."""
    truth = HIDDEN_TRUTH
    score = (truth["base"] + truth["temp"][hypothesis["temp"]]
             + truth["additive"][hypothesis["additive"]] + truth["conc"][hypothesis["conc"]])
    synergy = truth["synergy"]
    if hypothesis["additive"] == synergy["additive"] and hypothesis["conc"] >= synergy["min_conc"]:
        score += synergy["bonus"]
    return score


# ---------------------------------------------------------------------------
# 4. 헬퍼 함수
# ---------------------------------------------------------------------------
def key_of(hypothesis: dict) -> tuple:
    return hypothesis["temp"], hypothesis["additive"], hypothesis["conc"]


def describe(hypothesis: dict) -> str:
    return f"{hypothesis['temp']}℃ · {hypothesis['additive']} · {hypothesis['conc']}M"


def predict(hypothesis: dict, knowledge: list[dict]) -> int:
    """판정자의 예상 점수 = 통념(JUDGE_PRIOR) + 메타 리뷰가 알려 준 지식의 보정."""
    prior = JUDGE_PRIOR
    score = (prior["base"] + prior["temp"][hypothesis["temp"]]
             + prior["additive"][hypothesis["additive"]] + prior["conc"][hypothesis["conc"]])
    for rule in knowledge:
        if hypothesis["additive"] == rule["additive"] and hypothesis["conc"] >= rule["min_conc"]:
            score += rule["bonus"]
    return score


def novelty(hypothesis: dict, tried: list[dict]) -> int:
    """아직 한 번도 실험하지 않은 요소 값의 개수. 클수록 미지의 영역이다."""
    return sum(
        all(other[factor] != hypothesis[factor] for other in tried)
        for factor in SEARCH_SPACE
    )


def mutate(hypothesis: dict) -> list[dict]:
    """요소 하나를 이웃 값으로 바꾼 변형들을 만든다. (Evolution)"""
    variants = []
    for factor in ["temp", "conc", "additive"]:
        values = SEARCH_SPACE[factor]
        index = values.index(hypothesis[factor])
        for neighbor in [index - 1, index + 1]:
            if 0 <= neighbor < len(values):
                variant = {key: hypothesis[key] for key in SEARCH_SPACE} | {factor: values[neighbor]}
                variant["origin"] = (f"{hypothesis['id']} 변형 ({FACTOR_LABELS[factor]} "
                                     f"{hypothesis[factor]} → {values[neighbor]})")
                variants.append(variant)
    return variants


def format_knowledge(knowledge: list[dict]) -> str:
    return "\n".join(rule["text"] for rule in knowledge) or "(없음)"


# ---------------------------------------------------------------------------
# 5. Fake 모델 정의
#    실제 서비스에서는 이 자리에 ChatOpenAI 등을 넣으면 된다.
# ---------------------------------------------------------------------------
class FakeGeneratorLLM(SimpleChatModel):
    """1라운드는 브레인스토밍, 이후는 상위 · 놀라운 결과의 변형 + 미시도 영역 하나를 제안한다."""

    @property
    def _llm_type(self) -> str:
        return "fake-generator-llm"

    def _call(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> str:
        context = json.loads(messages[-1].content)
        if context["round"] == 1:
            hypotheses = [{**h, "origin": "초기 브레인스토밍"} for h in FAKE_BRAINSTORM]
            return json.dumps({"hypotheses": hypotheses}, ensure_ascii=False)

        tried = context["tried"]
        tried_keys = {key_of(h) for h in tried}
        parents = context["surprises"] + [h for h in context["top_results"] if h not in context["surprises"]]

        hypotheses = []
        for parent in parents:
            for variant in mutate(parent):
                if key_of(variant) not in tried_keys and key_of(variant) not in {key_of(h) for h in hypotheses}:
                    hypotheses.append(variant)

        # 미시도 영역: 아직 한 번도 안 써 본 첨가제를 가장 무난한 조건으로 하나 넣는다.
        untried = [a for a in SEARCH_SPACE["additive"] if all(h["additive"] != a for h in tried)]
        if untried:
            hypotheses.insert(min(len(hypotheses), context["max_candidates"] - 1),
                              {"temp": 25, "additive": untried[0], "conc": 1.0, "origin": "미시도 첨가제 탐색"})
        return json.dumps({"hypotheses": hypotheses[:context["max_candidates"]]}, ensure_ascii=False)


class FakeJudgeLLM(SimpleChatModel):
    """통념(JUDGE_PRIOR)과 학습된 지식으로 두 가설 중 더 유망한 쪽을 고른다."""

    @property
    def _llm_type(self) -> str:
        return "fake-judge-llm"

    def _call(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> str:
        context = json.loads(messages[-1].content)
        a, b, knowledge = context["A"], context["B"], context["knowledge"]
        score_a, score_b = predict(a, knowledge), predict(b, knowledge)
        winner = "A" if score_a >= score_b else "B"

        better, worse = (a, b) if winner == "A" else (b, a)
        applies = lambda h: any(h["additive"] == r["additive"] and h["conc"] >= r["min_conc"] for r in knowledge)
        if applies(better) and not applies(worse):
            reason = f"학습된 지식: {better['additive']} + {better['conc']}M 는 통념보다 좋다"
        elif better["additive"] != worse["additive"]:
            reason = f"{better['additive']} 첨가제가 {worse['additive']}보다 유망"
        elif better["temp"] != worse["temp"]:
            reason = f"{better['temp']}℃ 가 더 안정적"
        else:
            reason = f"농도 {better['conc']}M 가 더 적절"
        return json.dumps({"winner": winner, "reason": reason}, ensure_ascii=False)


generator_chain = (
    ChatPromptTemplate.from_messages([
        ("system", GENERATOR_SYSTEM_PROMPT),
        ("user", "{input}"),
    ])
    | FakeGeneratorLLM()
    | StrOutputParser()
)

judge_chain = (
    ChatPromptTemplate.from_messages([
        ("system", JUDGE_SYSTEM_PROMPT),
        ("user", "{input}"),
    ])
    | FakeJudgeLLM()
    | StrOutputParser()
)


# ---------------------------------------------------------------------------
# 6. 노드 정의
# ---------------------------------------------------------------------------
def generate_node(state: ResearchState) -> dict:
    """[D1] 가설 후보를 만든다. 2라운드부터는 상위 · 놀라운 결과를 변형한다. (Generation · Evolution)"""
    round_no = state["round"] + 1
    print(f"\n----- 라운드 {round_no}/{MAX_ROUNDS} -----")
    print(f"[D1] generate: {'초기 브레인스토밍' if round_no == 1 else '상위 · 놀라운 결과 변형 + 미시도 영역'}")

    experiments = state["experiments"]
    top_results = sorted(experiments, key=lambda e: -e["measured"])[:2]
    surprises = [e for e in experiments if e["measured"] - e["predicted"] >= SURPRISE_THRESHOLD]
    context = {
        "goal": state["goal"],
        "round": round_no,
        "max_candidates": MAX_CANDIDATES,
        "search_space": SEARCH_SPACE,
        "top_results": [{k: e[k] for k in ["id", "temp", "additive", "conc"]} for e in top_results],
        "surprises": [{k: e[k] for k in ["id", "temp", "additive", "conc"]} for e in surprises],
        "tried": [{k: e[k] for k in ["temp", "additive", "conc"]} for e in experiments],
    }
    reply = generator_chain.invoke({"input": json.dumps(context, ensure_ascii=False),
                                    "max_candidates": MAX_CANDIDATES})
    try:
        proposals = json.loads(reply)["hypotheses"]
    except (json.JSONDecodeError, KeyError):
        proposals = []

    candidates = []
    for i, proposal in enumerate(proposals):
        candidate = {**proposal, "id": f"H{state['next_id'] + i}"}
        candidates.append(candidate)
        print(f"    {candidate['id']:<4} {describe(candidate):<18} ← {candidate['origin']}")
    return {"round": round_no, "candidates": candidates, "next_id": state["next_id"] + len(candidates)}


def review_node(state: ResearchState) -> dict:
    """[D2] 제약을 어기거나 이미 실험했거나 서로 겹치는 가설을 걸러낸다. (Reflection · Proximity)"""
    print("\n[D2] review: 안전 규칙 · 중복 검사")
    seen = {key_of(e) for e in state["experiments"]}
    reviewed = []
    for candidate in state["candidates"]:
        if violates_safety(candidate):
            print(f"    ✗ {candidate['id']} 제거: 안전 규칙 위반 (60℃ + 2.0M)")
        elif key_of(candidate) in seen:
            print(f"    ✗ {candidate['id']} 제거: 이미 실험했거나 다른 후보와 같은 조합")
        else:
            reviewed.append(candidate)
            seen.add(key_of(candidate))
    print(f"    → {len(reviewed)}개 통과")
    return {"reviewed": reviewed}


def rank_node(state: ResearchState) -> dict:
    """[D3] 판정자가 후보를 1:1 로 비교하고, 결과로 Elo 점수를 갱신한다. (Ranking · Tournament)"""
    print("\n[D3] rank: Elo 토너먼트 (판정자 LLM 의 1:1 비교)")
    candidates = [dict(c, elo=ELO_INITIAL) for c in state["reviewed"]]

    for a, b in combinations(candidates, 2):
        reply = judge_chain.invoke({"input": json.dumps(
            {"goal": state["goal"], "A": a, "B": b, "knowledge": state["knowledge"]}, ensure_ascii=False)})
        verdict = json.loads(reply)
        winner, loser = (a, b) if verdict["winner"] == "A" else (b, a)

        expected = 1 / (1 + 10 ** ((loser["elo"] - winner["elo"]) / 400))
        winner["elo"] += ELO_K * (1 - expected)
        loser["elo"] -= ELO_K * (1 - expected)
        print(f"    {a['id']} vs {b['id']} → {winner['id']} 승 ({verdict['reason']})")

    ranked = sorted(candidates, key=lambda c: -c["elo"])
    print("    순위: " + " > ".join(f"{c['id']}({c['elo']:.0f})" for c in ranked))
    return {"ranked": ranked}


def experiment_node(state: ResearchState) -> dict:
    """[D4] 실험 예산만큼 고른다: 순위 상위(활용) + 가장 새로운 가설(탐색). 고른 가설만 실험한다."""
    exploit_count = max(0, EXPERIMENTS_PER_ROUND - state["exploration_slots"])
    exploit = state["ranked"][:exploit_count]
    remaining = state["ranked"][exploit_count:]

    # 탐색: 아직 안 해 본 요소 값이 가장 많은 가설. 동률이면 판정자가 가장 낮게 본(선입견이 가장 강한) 가설.
    tried = state["experiments"] + exploit
    explore = sorted(remaining, key=lambda c: (-novelty(c, tried), c["elo"]))[:state["exploration_slots"]]

    print(f"\n[D4] experiment: 활용 {len(exploit)}개 + 탐색 {len(explore)}개 실험")
    results = []
    for role, hypothesis in [("활용", h) for h in exploit] + [("탐색", h) for h in explore]:
        predicted = predict(hypothesis, state["knowledge"])
        measured = run_experiment(hypothesis)
        gap = measured - predicted
        flag = "  ★ 예상 밖!" if abs(gap) >= SURPRISE_THRESHOLD else ""
        print(f"    [{role}] {hypothesis['id']:<4} {describe(hypothesis):<18} "
              f"예측 {predicted} → 실측 {measured} ({gap:+d}){flag}")
        results.append({**hypothesis, "role": role, "round": state["round"],
                        "predicted": predicted, "measured": measured})
    return {"experiments": results}


def meta_review_node(state: ResearchState) -> dict:
    """[D5] 이번 라운드의 놀라운 결과에서 지식을 뽑고, 연구를 계속할지 정한다. (Meta-review)"""
    print("\n[D5] meta_review: 예측과 실측 비교 → 지식 추출")
    this_round = [e for e in state["experiments"] if e["round"] == state["round"]]
    known = {(rule["additive"], rule["min_conc"]) for rule in state["knowledge"]}

    new_knowledge = []
    for result in this_round:
        gap = result["measured"] - result["predicted"]
        if gap >= SURPRISE_THRESHOLD and (result["additive"], result["conc"]) not in known:
            rule = {
                "additive": result["additive"],
                "min_conc": result["conc"],
                "bonus": gap,
                "text": f"{result['additive']} 첨가제는 {result['conc']}M 이상에서 통념보다 약 {gap}점 더 좋다 "
                        f"(근거: {result['id']} 실험)",
            }
            new_knowledge.append(rule)
            known.add((result["additive"], result["conc"]))
            print(f"    + 새 지식: {rule['text']}")
    if not new_knowledge:
        print("    (새 지식 없음: 결과가 모두 예상 범위 안)")

    best = max(state["experiments"], key=lambda e: e["measured"])
    done = best["measured"] >= TARGET_SCORE or state["round"] >= MAX_ROUNDS
    reason = "목표 달성" if best["measured"] >= TARGET_SCORE else ("최대 라운드 도달" if done else "목표 미달 → 다음 라운드")
    print(f"    현재 최고: {best['id']} {describe(best)} = {best['measured']}점 → {reason}")
    return {"knowledge": new_knowledge, "done": done}


def route_after_meta_review(state: ResearchState) -> str:
    return END if state["done"] else "generate"


# ---------------------------------------------------------------------------
# 7. 그래프 구성
#    START → generate → review → rank → experiment → meta_review ─┬─ (목표 미달 & 라운드 남음) → generate
#                                                                └─ (목표 달성 / 최대 라운드) → END
# ---------------------------------------------------------------------------
graph_builder = StateGraph(ResearchState)

graph_builder.add_node("generate", generate_node)
graph_builder.add_node("review", review_node)
graph_builder.add_node("rank", rank_node)
graph_builder.add_node("experiment", experiment_node)
graph_builder.add_node("meta_review", meta_review_node)

graph_builder.add_edge(START, "generate")
graph_builder.add_edge("generate", "review")
graph_builder.add_edge("review", "rank")
graph_builder.add_edge("rank", "experiment")
graph_builder.add_edge("experiment", "meta_review")
graph_builder.add_conditional_edges("meta_review", route_after_meta_review, ["generate", END])

research_agent = graph_builder.compile()


# ---------------------------------------------------------------------------
# 8. 실행
# ---------------------------------------------------------------------------
def run_research(exploration_slots: int) -> dict:
    print(f"\n[M1] 연구 목표: {RESEARCH_GOAL}")
    print(f"     전략: 라운드당 실험 {EXPERIMENTS_PER_ROUND}개 중 탐색 {exploration_slots}개 · 최대 {MAX_ROUNDS}라운드")

    final_state = research_agent.invoke({
        "goal": RESEARCH_GOAL,
        "exploration_slots": exploration_slots,
        "round": 0,
        "next_id": 1,
        "experiments": [],
        "knowledge": [],
        "done": False,
    })

    experiments = final_state["experiments"]
    best = max(experiments, key=lambda e: e["measured"])
    total = len(SEARCH_SPACE["temp"]) * len(SEARCH_SPACE["additive"]) * len(SEARCH_SPACE["conc"])

    print("\n[M2] 연구 보고서")
    print(f"    최고 조합: {best['id']} {describe(best)} = {best['measured']}점 "
          f"({'목표 달성' if best['measured'] >= TARGET_SCORE else '목표 미달'}, 라운드 {best['round']} · {best['role']})")
    print(f"    실험 수: {len(experiments)} / 전체 {total} 조합 ({len(experiments) / total:.0%})")
    print("    배운 지식: " + (format_knowledge(final_state["knowledge"]).replace("\n", "\n               ")
                             if final_state["knowledge"] else "(없음 - 판정자의 통념이 그대로 남음)"))
    return {"best": best, "experiments": len(experiments), "knowledge": len(final_state["knowledge"])}


def main() -> None:
    print("## Exploration and Discovery 연구 에이전트 실행 ##")

    if "--demo" in sys.argv:
        results = {}
        for title, slots in [("1) 활용만 (탐색 슬롯 0)", 0), ("2) 탐색 + 활용 (탐색 슬롯 1)", 1)]:
            print("\n" + "=" * 80)
            print(title)
            results[title] = run_research(slots)

        print("\n" + "=" * 80)
        print("[비교] 같은 실험 예산, 다른 전략")
        for title, result in results.items():
            best = result["best"]
            print(f"    {title}: 최고 {best['measured']}점 ({describe(best)}) · "
                  f"실험 {result['experiments']}회 · 새 지식 {result['knowledge']}개")
        return

    print(f"\n연구 목표: {RESEARCH_GOAL}")
    print(f"라운드당 실험 {EXPERIMENTS_PER_ROUND}개 중 몇 개를 탐색에 쓸지 입력하세요. (0~{EXPERIMENTS_PER_ROUND}, 종료: q)")

    while True:
        try:
            answer = input("\n탐색 슬롯> ").strip()
        except (EOFError, KeyboardInterrupt):    # Ctrl+D / Ctrl+C 도 오류 없이 종료
            print()
            break

        if answer.lower() in {"q", "quit", "exit"}:
            break
        if not answer.isdigit() or not 0 <= int(answer) <= EXPERIMENTS_PER_ROUND:
            print(f"0 부터 {EXPERIMENTS_PER_ROUND} 사이의 숫자를 입력하세요.")
            continue
        run_research(int(answer))

    print("에이전트를 종료합니다.")


if __name__ == "__main__":
    main()
