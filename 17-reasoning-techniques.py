"""
17. Reasoning Techniques 패턴

LLM 에게 어려운 질문을 한 번에 답하라고 하면, 필요한 사실을 빠뜨리거나 계산을 틀리거나 모르는 것을 지어낸다.
추론 기법(Reasoning Techniques)은 "답을 바로 내지 말고 생각하는 과정을 거치게" 만들어 정확도를 높이는 방법들이다.
이 예제는 그중 에이전트에서 자주 함께 쓰는 기법들을 하나의 "딥 리서치" 흐름으로 엮는다.

    분해 · CoT (Decomposition, Chain-of-Thought) : 답에 필요한 사실이 무엇인지 단계적으로 생각(rationale)하고,
                                                  질문을 여러 개의 검색 질의로 쪼갠다.
    ReAct (Reason + Act)                         : 생각(무엇이 부족한가) → 행동(검색) → 관찰(검색 결과)을 반복한다.
    자기 교정 (Self-Correction / Reflection)     : 모은 자료를 스스로 검토해 "지식 공백(knowledge gap)"을 찾고,
                                                  공백을 메울 후속 질의를 만든다.
    PAL (Program-Aided Language model)           : 계산은 LLM 이 머릿속으로 하지 않고, 파이썬 코드를 써서 실행기에 맡긴다.
    추론 시간 확장 (Scaling Inference-Time Compute) : 질의 수 · 리서치 루프 수를 늘릴수록 더 많이 생각하고 더 정확해진다.
                                                  대신 비용과 지연이 늘어나므로 상한(MAX_RESEARCH_LOOPS)을 둔다.

이 예제는 "질문을 조사해 출처와 함께 답하는 딥 리서치 에이전트"다.

흐름:
    M1. 사용자 질문 입력
      → [리서치 그래프] R1. generate_query : 필요한 사실을 단계적으로 생각(CoT) → 검색 질의 N개 + 계산 필요 여부
                       → (Send × N, 병렬) R2. web_research : 질의마다 웹 검색 → 출처 번호([S1]...)를 붙인 요약
                       → R3. reflection : 모은 요약을 검토 → 충분한가? 지식 공백은? 후속 질의는?
                              ├─ 부족 & 루프 남음 → 후속 질의를 Send 로 다시 R2 (ReAct 루프)
                              ├─ 충분 & 계산 필요 → R4. compute : LLM 이 파이썬 코드 작성 → 실행기로 계산 (PAL)
                              └─ 충분 / 최대 루프 → R5. finalize_answer
                       → R5. finalize_answer : 요약 + 계산 결과로 최종 답변 작성 · 출처 인용 (부족하면 부족하다고 밝힘)
      → M2. 답변 · 인용 출처 · 추론 과정(질의 수, 루프 수, 계산 코드) 출력

왜 쓰는가:
    - 질문을 질의 여러 개로 쪼개 병렬로 찾으면, 한 번의 검색으로는 놓치는 사실까지 모을 수 있다.
    - 스스로 지식 공백을 점검하므로 "자료가 모자란 채로 그럴듯하게 답하는" 일을 줄인다.
    - LLM 은 산술에 약하다. 숫자는 코드로 계산해야 틀리지 않는다.
    - 루프 상한을 두면 정확도와 비용 사이에서 원하는 지점을 고를 수 있다. (16. Resource-Aware Optimization 과 연결)

다른 패턴과의 차이:
    - 04. Reflection 은 "만든 결과물"을 비평해 고친다. 여기의 reflection 은 "모은 지식"을 점검해 더 찾으러 간다.
    - 06. Planning 은 처음에 세운 계획을 실행한다. 여기서는 관찰 결과에 따라 다음 행동(후속 질의)이 매번 바뀐다.
    - 03. Parallelization 의 병렬 실행을 LangGraph 의 Send 로 구현해, 질의 개수만큼 노드를 동적으로 펼친다.

원래 스케치와의 대응:
    - 원래 스케치는 두 부분이었다.
        (1) Google ADK: RootAgent 가 SearchAgent(google_search) 와 CodeAgent(BuiltInCodeExecutor) 를 AgentTool 로 감싸 쓰는 구조.
            ADK 에서는 내장 도구(google_search, 코드 실행)를 다른 도구와 한 에이전트에 함께 넣을 수 없어서,
            내장 도구마다 전용 에이전트를 만들고 그 에이전트를 도구로 감싸 루트 에이전트에 붙인다.
        (2) LangGraph: Gemini 풀스택 예제의 "pro-search-agent" 그래프
            generate_query → (continue_to_web_research) → web_research → reflection → (evaluate_research) → finalize_answer
    - 여기서는 (2) 의 그래프 구조를 그대로 살리고, (1) 의 두 능력을 노드로 옮겼다.
        SearchAgent (google_search)        → R2. web_research 노드 + 코드 안의 FAKE_SEARCH_INDEX
        CodeAgent (BuiltInCodeExecutor)    → R4. compute 노드 + 제한된 파이썬 실행기 (PAL)
        Gemini 2.0 Flash                   → 프롬프트 종류에 따라 답하는 규칙 기반 Fake 모델
    - 원래 스케치의 문제도 함께 고쳤다.
        · ADK Agent 의 인자 이름 오타 instructions → instruction
        · code_executor=[BuiltInCodeExecutor] (클래스를 리스트로 전달) → BuiltInCodeExecutor() 인스턴스여야 한다
        · StateGraph(..., coding_schema=...) 오타 → config_schema
        · StateGraph · START · END · OverallState · Configuration 과 노드 함수들이 정의/임포트되지 않았던 문제
    - 실제 서비스에서는 Fake 모델 자리에 ChatGoogleGenerativeAI(model="gemini-2.0-flash") 를,
      검색 자리에 google_search 그라운딩을, 실행기 자리에 ADK BuiltInCodeExecutor 같은 격리된 샌드박스를 넣으면 된다.

학습용이므로 실제 API 대신 Fake 모델과 Fake 검색 도구를 사용한다.
아래 예시 질문을 입력하면 각 경로를 직접 확인할 수 있다.
    1) 한국의 합계출산율은 2015년에 비해 2023년에 몇 퍼센트 줄었어?
                                     → 루프 1: 2015년 값이 없음(지식 공백) → 루프 2: 후속 질의로 찾음 → PAL 계산 → 답변
    2) LangGraph 와 Google ADK 는 어떻게 달라?
                                     → 질의 2개 병렬 검색 → 루프 1 에서 충분 → 계산 없이 답변
    3) 2030년 한국 인구는 정확히 몇 명이야?
                                     → 끝까지 확정 값을 못 찾음 → 최대 루프 도달 → 지어내지 않고 "찾지 못했다"고 답변
`python 17-reasoning-techniques.py --demo` 로 실행하면 위 예시를 차례로 자동 실행한다.
"""
import json
import operator
import re
import sys
from typing import Annotated, Any, TypedDict

from langchain_core.language_models.chat_models import SimpleChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END
from langgraph.types import Send


# ---------------------------------------------------------------------------
# 1. 설정 · 상수
# ---------------------------------------------------------------------------
# 추론 시간 확장의 손잡이: 값을 키울수록 더 많이 찾고 더 오래 생각한다. (= 비용 · 지연 증가)
NUM_INITIAL_QUERIES = 3       # R1 에서 만들 최대 질의 수
MAX_FOLLOW_UP_QUERIES = 2     # R3 에서 한 번에 보낼 최대 후속 질의 수
MAX_RESEARCH_LOOPS = 2        # 검색 → 점검 루프의 최대 횟수

# PAL 실행기에서 허용할 내장 함수. 실제로는 컨테이너 등 격리된 샌드박스에서 실행해야 한다.
SAFE_BUILTINS = {"round": round, "abs": abs, "min": min, "max": max, "sum": sum, "len": len}

# 프롬프트들: 출력이 분기 조건이 되는 단계는 JSON 으로만 답하게 한다. ({{ }} 는 템플릿 이스케이프)
QUERY_SYSTEM_PROMPT = """당신은 리서치 질의 생성기입니다.
먼저 질문에 답하려면 어떤 사실이 필요한지 단계적으로 생각(rationale)하세요.
그다음 그 사실들을 찾기 위한 웹 검색 질의를 최대 {num_queries}개 만들고, 답에 수치 계산이 필요한지 판단하세요.
반드시 JSON 으로만 답하세요: {{"rationale": "...", "queries": ["..."], "needs_calculation": false}}"""

REFLECTION_SYSTEM_PROMPT = """당신은 리서치 검토자입니다.
[리서치 요약] 이 [질문] 에 답하기에 충분한지 검토하세요.
부족하다면 무엇이 빠졌는지(knowledge_gap) 쓰고, 그것을 찾을 후속 검색 질의를 만드세요.
반드시 JSON 으로만 답하세요: {{"is_sufficient": false, "knowledge_gap": "...", "follow_up_queries": ["..."]}}"""

COMPUTE_SYSTEM_PROMPT = """당신은 계산 코드 작성기입니다.
[리서치 요약] 에서 필요한 숫자를 변수로 옮기고, [질문] 에 답하는 값을 계산하는 파이썬 코드를 쓰세요.
암산하지 말고 코드로만 계산하세요. 최종 값은 반드시 result 변수에 담으세요.
코드는 ```python 블록 하나로만 답하세요."""

FINAL_SYSTEM_PROMPT = """당신은 리서치 보고서 작성자입니다.
[리서치 요약] 과 [계산 결과] 만 근거로 [질문] 에 답하세요. 문장마다 근거 출처 번호([S1] 등)를 붙이세요.
근거가 부족한 내용은 지어내지 말고 "찾지 못했다"고 밝히세요."""

# 사용자 메시지 템플릿: Fake 모델도 같은 블록 제목으로 내용을 읽는다.
RESEARCH_CONTEXT_TEMPLATE = """[질문]
{question}

[리서치 요약]
{summaries}

[계산 결과]
{calculation}"""

# 웹 검색 도구가 돌려줄 가상 검색 결과. keywords 가 질의에 모두 들어 있으면 그 문서가 검색된다.
# (원래 스케치의 google_search 역할. 앞에 있는 문서가 먼저 검색된다)
FAKE_SEARCH_INDEX = [
    {
        "keywords": ["합계출산율", "2023"],
        "title": "2023년 출생 통계 - 가상 통계청",
        "snippet": "2023년 합계출산율은 0.72명으로 역대 최저를 기록했다.",
        "link": "https://stats.example.com/birth-2023",
    },
    {
        "keywords": ["합계출산율", "2015"],
        "title": "2015년 출생 통계 - 가상 통계청",
        "snippet": "2015년 합계출산율은 1.24명으로 전년보다 소폭 올랐다.",
        "link": "https://stats.example.com/birth-2015",
    },
    {
        "keywords": ["합계출산율", "추이"],
        "title": "저출산 추이 해설 - 가상 경제신문",
        "snippet": "합계출산율은 2010년대 중반 이후 8년 연속 하락했다.",
        "link": "https://news.example.com/fertility-trend",
    },
    {
        "keywords": ["LangGraph"],
        "title": "LangGraph 문서 - 가상 개발자 블로그",
        "snippet": "LangGraph 는 노드와 엣지로 상태 그래프를 직접 설계하는 저수준 오케스트레이션 프레임워크다.",
        "link": "https://dev.example.com/langgraph",
    },
    {
        "keywords": ["ADK"],
        "title": "Google ADK 소개 - 가상 개발자 블로그",
        "snippet": "Google ADK 는 에이전트와 도구, 하위 에이전트를 선언해 조합하는 코드 우선 에이전트 개발 키트다.",
        "link": "https://dev.example.com/adk",
    },
    {
        "keywords": ["인구", "확정 통계"],
        "title": "인구 통계 안내 - 가상 통계청",
        "snippet": "인구 확정 통계는 해당 연도가 끝난 뒤에 발표된다.",
        "link": "https://stats.example.com/population-guide",
    },
    {
        "keywords": ["인구", "2030"],
        "title": "장래인구추계 - 가상 통계청",
        "snippet": "2030년 인구는 출산율과 이동 시나리오에 따라 달라지는 추계값만 있다.",
        "link": "https://stats.example.com/population-projection",
    },
]

# Fake 모델이 "알고 있는" 리서치 주제.
#   facts           : 답에 꼭 필요한 사실. pattern 이 리서치 요약에서 찾아지면 확보한 것으로 본다.
#   follow_up       : 그 사실이 빠졌을 때 reflection 이 만들 후속 질의
#   formula         : 계산이 필요한 주제에서 PAL 코드의 마지막 줄 (fact 이름을 변수로 쓴다)
#   answer_template : 모든 사실을 찾았을 때의 최종 답변 형식
FAKE_RESEARCH_TOPICS = [
    {
        "keywords": ["출산율"],
        "rationale": "2015년과 2023년의 합계출산율을 각각 찾은 뒤, 두 값으로 감소율을 계산해야 한다.",
        "queries": ["한국 합계출산율 2023년", "한국 합계출산율 추이"],
        "facts": [
            {"name": "tfr_2015", "label": "2015년 합계출산율",
             "pattern": r"2015년 합계출산율은 ([\d.]+)명", "follow_up": "한국 합계출산율 2015년"},
            {"name": "tfr_2023", "label": "2023년 합계출산율",
             "pattern": r"2023년 합계출산율은 ([\d.]+)명", "follow_up": "한국 합계출산율 2023년"},
        ],
        "formula": "round((tfr_2015 - tfr_2023) / tfr_2015 * 100, 1)",
        "answer_template": "한국의 합계출산율은 2015년 {tfr_2015}명에서 2023년 {tfr_2023}명으로 약 {result}% 줄었습니다.",
    },
    {
        "keywords": ["LangGraph", "ADK"],
        "rationale": "두 프레임워크가 각각 무엇인지 따로 찾은 뒤, 설계 방식의 차이를 비교해야 한다.",
        "queries": ["LangGraph 특징", "Google ADK 특징"],
        "facts": [
            {"name": "langgraph", "label": "LangGraph 의 특징",
             "pattern": r"(LangGraph 는 [^.]+다)\.", "follow_up": "LangGraph 프레임워크 설명"},
            {"name": "adk", "label": "Google ADK 의 특징",
             "pattern": r"(Google ADK 는 [^.]+다)\.", "follow_up": "Google ADK 프레임워크 설명"},
        ],
        "answer_template": "{langgraph}. 반면 {adk}. 즉 LangGraph 는 흐름을 직접 그리고, ADK 는 에이전트를 조합하는 데 초점을 둡니다.",
    },
    {
        "keywords": ["2030", "인구"],
        "rationale": "2030년 한국 인구의 확정 값이 발표되었는지 찾아야 한다.",
        "queries": ["한국 2030년 인구"],
        "facts": [
            {"name": "population_2030", "label": "2030년 인구 확정 값",
             "pattern": r"2030년 인구는 ([\d,]+)명", "follow_up": "2030년 인구 확정 통계"},
        ],
        "answer_template": "2030년 한국 인구는 {population_2030}명입니다.",
    },
]

DEMO_QUESTIONS = [
    "한국의 합계출산율은 2015년에 비해 2023년에 몇 퍼센트 줄었어?",
    "LangGraph 와 Google ADK 는 어떻게 달라?",
    "2030년 한국 인구는 정확히 몇 명이야?",
]


# ---------------------------------------------------------------------------
# 2. 상태(State) 정의
#    Annotated[list, operator.add] 필드는 병렬로 실행된 web_research 들이 돌려준 값을 덮어쓰지 않고 이어 붙인다.
# ---------------------------------------------------------------------------
class ResearchState(TypedDict):
    question: str                                   # 사용자 질문
    rationale: str                                  # R1 에서 생각한 "필요한 사실" (CoT)
    needs_calculation: bool                         # 답에 수치 계산이 필요한지
    search_queries: Annotated[list[str], operator.add]     # 지금까지 실행한 질의
    research_results: Annotated[list[str], operator.add]   # 질의별 요약 (출처 번호 포함)
    sources: Annotated[list[dict], operator.add]           # 출처 목록 {id, title, link}
    research_loop_count: int                        # 검색 → 점검 루프를 몇 번 돌았는지
    is_sufficient: bool                             # R3 판정: 자료가 충분한가
    knowledge_gap: str                              # R3 판정: 무엇이 부족한가
    follow_up_queries: list[str]                    # R3 판정: 다음 루프에서 검색할 질의
    calculation: str                                # R4 의 PAL 코드와 결과
    answer: str                                     # 최종 답변


class WebSearchState(TypedDict):
    """Send 로 web_research 노드 하나에 넘기는 입력. 질의마다 따로 만들어진다."""
    query: str
    source_id: str


# ---------------------------------------------------------------------------
# 3. 도구 정의
# ---------------------------------------------------------------------------
def web_search(query: str) -> dict | None:
    """웹 검색을 시뮬레이션한다. 질의에 키워드가 모두 들어 있는 첫 번째 가상 문서를 돌려준다."""
    for doc in FAKE_SEARCH_INDEX:
        if all(keyword in query for keyword in doc["keywords"]):
            return doc
    return None


def run_python(code: str) -> Any:
    """[PAL] LLM 이 쓴 코드를 실행하고 result 변수를 돌려준다.
    학습용으로 내장 함수만 제한했을 뿐 안전한 샌드박스가 아니다. 실제로는 격리된 실행 환경을 써야 한다.
    """
    namespace: dict[str, Any] = {}
    exec(code, {"__builtins__": SAFE_BUILTINS}, namespace)
    return namespace["result"]


# ---------------------------------------------------------------------------
# 4. Fake 모델 정의
#    실제 서비스에서는 이 자리에 ChatGoogleGenerativeAI(model="gemini-2.0-flash") 등을 넣으면 된다.
# ---------------------------------------------------------------------------
def extract_block(text: str, name: str) -> str:
    """'[이름]' 제목 아래의 블록 내용을 꺼낸다. (다음 '[' 제목 또는 끝까지)"""
    match = re.search(rf"\[{name}\]\n(.*?)(?=\n\n\[|\Z)", text, re.S)
    return match.group(1).strip() if match else ""


def find_topic(question: str) -> dict | None:
    for topic in FAKE_RESEARCH_TOPICS:
        if all(keyword in question for keyword in topic["keywords"]):
            return topic
    return None


def found_facts(topic: dict, summaries: str) -> dict[str, str]:
    """리서치 요약에서 pattern 으로 찾아진 사실만 {이름: 값} 으로 돌려준다."""
    facts = {}
    for fact in topic["facts"]:
        match = re.search(fact["pattern"], summaries)
        if match:
            facts[fact["name"]] = match.group(1)
    return facts


class FakeReasoningLLM(SimpleChatModel):
    """시스템 프롬프트의 종류(질의 생성 · 검토 · 계산 코드 · 최종 답변)에 따라 실제 LLM 처럼 답한다."""

    @property
    def _llm_type(self) -> str:
        return "fake-reasoning-llm"

    def _call(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> str:
        system, user = messages[0].content, messages[-1].content
        question = extract_block(user, "질문") or user
        topic = find_topic(question)

        if "질의 생성기" in system:
            return self._generate_queries(question, topic)
        if "리서치 검토자" in system:
            return self._reflect(topic, extract_block(user, "리서치 요약"))
        if "계산 코드 작성기" in system:
            return self._write_code(topic, extract_block(user, "리서치 요약"))
        return self._write_answer(topic, extract_block(user, "리서치 요약"), extract_block(user, "계산 결과"))

    @staticmethod
    def _generate_queries(question: str, topic: dict | None) -> str:
        if topic is None:
            return json.dumps({"rationale": "질문을 그대로 검색해 본다.", "queries": [question],
                               "needs_calculation": False}, ensure_ascii=False)
        return json.dumps({"rationale": topic["rationale"], "queries": topic["queries"],
                           "needs_calculation": "formula" in topic}, ensure_ascii=False)

    @staticmethod
    def _reflect(topic: dict | None, summaries: str) -> str:
        if topic is None:
            return json.dumps({"is_sufficient": True, "knowledge_gap": "", "follow_up_queries": []})

        found = found_facts(topic, summaries)
        missing = [fact for fact in topic["facts"] if fact["name"] not in found]
        return json.dumps({
            "is_sufficient": not missing,
            "knowledge_gap": ", ".join(f"{fact['label']} 없음" for fact in missing),
            "follow_up_queries": [fact["follow_up"] for fact in missing],
        }, ensure_ascii=False)

    @staticmethod
    def _write_code(topic: dict | None, summaries: str) -> str:
        if topic is None or "formula" not in topic:
            return "```python\nresult = None\n```"

        found = found_facts(topic, summaries)
        lines = ["# 리서치 요약에서 찾은 값"]
        lines += [f"{fact['name']} = {found[fact['name']]}    # {fact['label']}" for fact in topic["facts"]]
        lines += ["", f"result = {topic['formula']}"]
        return "```python\n" + "\n".join(lines) + "\n```"

    @staticmethod
    def _write_answer(topic: dict | None, summaries: str, calculation: str) -> str:
        if topic is None or summaries.startswith("(없음)"):
            return "관련 자료를 찾지 못해 답할 수 없습니다."

        # 사실을 찾은 요약 줄의 출처 번호만 인용한다.
        lines = summaries.splitlines()
        cited = [
            marker
            for line in lines
            if any(re.search(fact["pattern"], line) for fact in topic["facts"])
            for marker in re.findall(r"\[S\d+\]", line)
        ]
        found = found_facts(topic, summaries)
        missing = [fact["label"] for fact in topic["facts"] if fact["name"] not in found]

        if missing:
            checked = " ".join(lines)
            return (f"자료를 찾지 못해 다음 정보는 답할 수 없습니다: {', '.join(missing)}. "
                    f"확인된 내용은 다음과 같습니다: {checked}")

        result = calculation.rsplit("result = ", 1)[-1] if calculation else ""
        return topic["answer_template"].format(**found, result=result) + " " + "".join(dict.fromkeys(cited))


llm = FakeReasoningLLM()


def make_chain(system_prompt: str):
    """시스템 프롬프트 + 사용자 메시지 → LLM → 문자열 체인을 만든다."""
    return (
        ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            ("user", "{input}"),
        ])
        | llm
        | StrOutputParser()
    )


query_chain = make_chain(QUERY_SYSTEM_PROMPT)
reflection_chain = make_chain(REFLECTION_SYSTEM_PROMPT)
compute_chain = make_chain(COMPUTE_SYSTEM_PROMPT)
final_chain = make_chain(FINAL_SYSTEM_PROMPT)


# ---------------------------------------------------------------------------
# 5. 헬퍼 함수
# ---------------------------------------------------------------------------
def parse_json(reply: str, default: dict) -> dict:
    """LLM 의 JSON 응답을 파싱한다. 형식이 틀리면 프로그램을 멈추지 않고 default 로 진행한다."""
    try:
        return json.loads(reply)
    except json.JSONDecodeError:
        print(f"    ! JSON 을 해석할 수 없음: {reply!r} → 기본값으로 진행")
        return default


def extract_code(reply: str) -> str:
    """```python ... ``` 블록에서 코드만 꺼낸다."""
    match = re.search(r"```(?:python)?\n(.*?)```", reply, re.S)
    return (match.group(1) if match else reply).strip()


def format_research_context(state: ResearchState) -> str:
    return RESEARCH_CONTEXT_TEMPLATE.format(
        question=state["question"],
        summaries="\n".join(state["research_results"]) or "(없음)",
        calculation=state.get("calculation") or "(없음)",
    )


def to_sends(queries: list[str], done_count: int) -> list[Send]:
    """질의마다 web_research 노드 하나를 펼친다. 출처 번호는 지금까지 실행한 질의 수 다음부터 매긴다."""
    return [
        Send("web_research", {"query": query, "source_id": f"S{done_count + i + 1}"})
        for i, query in enumerate(queries)
    ]


# ---------------------------------------------------------------------------
# 6. 노드 정의
# ---------------------------------------------------------------------------
def generate_query_node(state: ResearchState) -> dict:
    """[R1] 필요한 사실을 단계적으로 생각(CoT)하고, 질문을 검색 질의 여러 개로 분해한다."""
    print("\n[R1] generate_query: 필요한 사실 생각 → 질의 분해")

    reply = query_chain.invoke({"input": state["question"], "num_queries": NUM_INITIAL_QUERIES})
    plan = parse_json(reply, {"rationale": "", "queries": [state["question"]], "needs_calculation": False})

    queries = plan["queries"][:NUM_INITIAL_QUERIES]
    print(f"    생각: {plan['rationale']}")
    for query in queries:
        print(f"    - 질의: {query}")
    print(f"    → 질의 {len(queries)}개 · 계산 필요: {plan['needs_calculation']}")
    return {
        "rationale": plan["rationale"],
        "needs_calculation": plan["needs_calculation"],
        "follow_up_queries": queries,
    }


def continue_to_web_research(state: ResearchState) -> list[Send]:
    """R1 에서 만든 질의마다 web_research 를 하나씩 병렬로 실행한다."""
    return to_sends(state["follow_up_queries"], done_count=0)


def web_research_node(state: WebSearchState) -> dict:
    """[R2] 질의 하나를 검색하고, 출처 번호를 붙인 요약을 돌려준다. (ReAct 의 Act · Observe)
    실제로는 LLM 이 검색 결과 여러 개를 읽고 요약하지만, 여기서는 첫 번째 결과의 snippet 을 요약으로 쓴다.
    """
    query, source_id = state["query"], state["source_id"]
    doc = web_search(query)

    if doc is None:
        print(f"\n[R2] web_research: '{query}' → 검색 결과 없음")
        return {"search_queries": [query], "research_results": [f"'{query}' 검색 결과 없음."]}

    print(f"\n[R2] web_research: '{query}' → [{source_id}] {doc['title']}")
    return {
        "search_queries": [query],
        "research_results": [f"{doc['snippet']} [{source_id}]"],
        "sources": [{"id": source_id, "title": doc["title"], "link": doc["link"]}],
    }


def reflection_node(state: ResearchState) -> dict:
    """[R3] 모은 요약을 검토해 충분한지, 무엇이 부족한지, 무엇을 더 찾을지 판단한다. (자기 교정)"""
    loop_count = state.get("research_loop_count", 0) + 1
    print(f"\n[R3] reflection: 리서치 루프 {loop_count}/{MAX_RESEARCH_LOOPS} 점검 (요약 {len(state['research_results'])}개)")

    reply = reflection_chain.invoke({"input": format_research_context(state)})
    review = parse_json(reply, {"is_sufficient": True, "knowledge_gap": "", "follow_up_queries": []})

    if review["is_sufficient"]:
        print("    → 충분함")
    else:
        print(f"    → 지식 공백: {review['knowledge_gap']}")
        if loop_count >= MAX_RESEARCH_LOOPS:
            print("    → 최대 루프 도달: 더 찾지 않고 지금까지의 자료로 답한다")
        else:
            print(f"    → 후속 질의: {review['follow_up_queries']}")
    return {
        "research_loop_count": loop_count,
        "is_sufficient": review["is_sufficient"],
        "knowledge_gap": review["knowledge_gap"],
        "follow_up_queries": review["follow_up_queries"][:MAX_FOLLOW_UP_QUERIES],
    }


def evaluate_research(state: ResearchState) -> str | list[Send]:
    """부족하고 루프가 남았으면 후속 질의로 다시 검색, 충분하면 (필요할 때) 계산, 아니면 최종 답변으로 보낸다."""
    if not state["is_sufficient"] and state["research_loop_count"] < MAX_RESEARCH_LOOPS:
        return to_sends(state["follow_up_queries"], done_count=len(state["search_queries"]))
    if state["is_sufficient"] and state["needs_calculation"]:
        return "compute"
    return "finalize_answer"


def compute_node(state: ResearchState) -> dict:
    """[R4] LLM 은 계산 코드만 쓰고, 계산은 실행기가 한다. (PAL)"""
    print("\n[R4] compute: LLM 이 계산 코드 작성 → 실행기로 계산 (PAL)")

    code = extract_code(compute_chain.invoke({"input": format_research_context(state)}))
    for line in code.splitlines():
        print(f"    | {line}")

    try:
        result = run_python(code)
    except Exception as error:    # 코드가 틀려도 그래프를 멈추지 않고 계산 없이 답하게 한다
        print(f"    ! 실행 실패: {error!r} → 계산 결과 없이 진행")
        return {"calculation": ""}

    print(f"    → result = {result}")
    return {"calculation": f"{code}\n# 실행 결과\nresult = {result}"}


def finalize_answer_node(state: ResearchState) -> dict:
    """[R5] 요약과 계산 결과만 근거로 최종 답변을 쓰고 출처를 인용한다."""
    print("\n[R5] finalize_answer: 근거 기반 최종 답변 작성")
    answer = final_chain.invoke({"input": format_research_context(state)})
    return {"answer": answer}


# ---------------------------------------------------------------------------
# 7. 그래프 구성
#    START → generate_query ─(Send × N)→ web_research → reflection ─┬─ (부족 & 루프 남음) ─(Send)→ web_research
#                                                                  ├─ (충분 & 계산 필요) → compute → finalize_answer → END
#                                                                  └─ (충분 / 최대 루프) ─────────→ finalize_answer → END
#    원래 스케치의 pro-search-agent 그래프에 compute 노드(PAL)를 추가했다.
# ---------------------------------------------------------------------------
graph_builder = StateGraph(ResearchState)

graph_builder.add_node("generate_query", generate_query_node)
graph_builder.add_node("web_research", web_research_node)
graph_builder.add_node("reflection", reflection_node)
graph_builder.add_node("compute", compute_node)
graph_builder.add_node("finalize_answer", finalize_answer_node)

graph_builder.add_edge(START, "generate_query")
graph_builder.add_conditional_edges("generate_query", continue_to_web_research, ["web_research"])
graph_builder.add_edge("web_research", "reflection")
graph_builder.add_conditional_edges(
    "reflection",
    evaluate_research,
    ["web_research", "compute", "finalize_answer"],
)
graph_builder.add_edge("compute", "finalize_answer")
graph_builder.add_edge("finalize_answer", END)

research_agent = graph_builder.compile(name="pro-search-agent")


# ---------------------------------------------------------------------------
# 8. 실행
# ---------------------------------------------------------------------------
def handle_question(question: str) -> None:
    print(f"\n[M1] 질문: {question}")

    initial_state = {
        "question": question,
        "search_queries": [],
        "research_results": [],
        "sources": [],
        "research_loop_count": 0,
        "calculation": "",
    }
    final_state = research_agent.invoke(initial_state)

    answer = final_state["answer"]
    print(f"\n[M2] 답변: {answer}")

    cited_sources = [source for source in final_state["sources"] if f"[{source['id']}]" in answer]
    if cited_sources:
        print("     출처:")
        for source in cited_sources:
            print(f"       [{source['id']}] {source['title']} | {source['link']}")

    print(f"     추론 과정: 질의 {len(final_state['search_queries'])}개 · "
          f"리서치 루프 {final_state['research_loop_count']}회 · "
          f"PAL 계산 {'사용' if final_state['calculation'] else '안 함'}")


def main() -> None:
    print("## Reasoning Techniques 딥 리서치 에이전트 실행 ##")
    print(f"설정: 초기 질의 최대 {NUM_INITIAL_QUERIES}개 · 후속 질의 최대 {MAX_FOLLOW_UP_QUERIES}개 · "
          f"리서치 루프 최대 {MAX_RESEARCH_LOOPS}회")

    if "--demo" in sys.argv:
        for question in DEMO_QUESTIONS:
            print("\n" + "=" * 80)
            handle_question(question)
        return

    print("\n조사할 질문을 입력하세요. (종료: q)")
    print("예시:\n    " + "\n    ".join(DEMO_QUESTIONS))

    while True:
        try:
            question = input("\n질문> ").strip()
        except (EOFError, KeyboardInterrupt):    # Ctrl+D / Ctrl+C 도 오류 없이 종료
            print()
            break

        if question.lower() in {"q", "quit", "exit"}:
            break
        if not question:
            continue
        handle_question(question)

    print("에이전트를 종료합니다.")


if __name__ == "__main__":
    main()
