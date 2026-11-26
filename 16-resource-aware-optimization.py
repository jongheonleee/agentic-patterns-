"""
16. Resource-Aware Optimization 패턴

모든 요청을 가장 비싸고 똑똑한 모델로 처리하면 품질은 좋지만 비용과 지연 시간이 금방 감당할 수 없게 된다.
반대로 모든 요청을 가장 싼 모델로 처리하면 어려운 질문에서 틀린 답을 낸다.
이 패턴은 요청의 난이도와 남은 자원(예산 · 시간 · 토큰)을 함께 보고,
"이 요청을 처리할 수 있는 가장 저렴한 수단"을 골라 쓰도록 에이전트를 설계하는 패턴이다.

    분류 (Classification) : 값싼 모델로 요청을 simple / reasoning / internet_search 중 하나로 분류한다.
                            분류 자체는 쉬운 작업이므로 비싼 모델을 쓸 필요가 없다.
    선택 (Selection)      : 분류마다 가장 알맞은 모델을 정해 두고(PREFERRED_MODEL), 호출 전에 예상 비용을 계산한다.
    예산 (Budget)         : 예상 비용이 남은 세션 예산을 넘으면 더 싼 모델로 낮춘다(Downgrade).
                            가장 싼 모델로도 감당할 수 없으면 LLM 을 부르지 않고 예산 초과를 알린다.
    측정 (Accounting)     : 호출이 끝나면 실제 토큰 수로 비용을 계산해 장부(UsageLedger)에 기록하고,
                            "라우팅 없이 항상 가장 비싼 모델로 처리했을 때"와 비교해 얼마나 아꼈는지 보여준다.

이 예제는 "질문 난이도에 따라 모델을 골라 쓰는 비용 인식 Q&A 에이전트"다.

흐름:
    M1. 사용자 질문 입력
      → [최적화 그래프] O1. classify       : 경량 모델(gpt-4o-mini)로 질문 분류 → JSON 파싱 (실패 시 simple)
                       → O2. select_model   : 분류별 선호 모델의 예상 비용 계산 → 남은 예산과 비교
                              ├─ 예산 안   → 선호 모델 사용
                              ├─ 예산 부족 → DOWNGRADE_PATH 를 따라 더 싼 모델로 낮춤
                              └─ 모두 부족 → O5. budget_exceeded : LLM 호출 없이 예산 초과 안내
                       → (internet_search 일 때만) O3. search : 웹 검색 도구 호출 (호출당 비용 발생)
                       → O4. generate       : 선택된 모델로 답변 생성 → 실제 토큰으로 비용 계산 · 장부 기록
      → M2. 답변 · 사용 모델 · 이번 요청 비용 · 남은 예산 출력
      → M3. (종료 시) 세션 비용 요약: 모델별 호출 수, 총비용, 항상 가장 비싼 모델을 쓴 경우 대비 절감액

왜 쓰는가:
    - 실제 서비스의 질문 대부분은 쉬운 질문이다. 쉬운 질문을 싼 모델로 보내기만 해도 비용이 크게 줄어든다.
    - 추론 모델은 보이지 않는 "생각 토큰"까지 과금된다. 꼭 필요한 질문에만 써야 한다.
    - 검색 같은 도구 호출에도 비용과 지연이 있다. 최신 정보가 필요할 때만 호출한다.
    - 예산을 코드로 강제하면 폭주하는 에이전트가 비용을 무한히 쓰는 일을 막을 수 있다.

02. Routing 과의 차이:
    - 02 는 "어떤 핸들러가 이 일을 할 줄 아는가"로 분기한다. (기능에 따른 라우팅)
    - 16 은 "누가 이 일을 가장 싸게 충분히 잘 하는가"로 분기하고, 남은 예산에 따라 결정을 바꾼다. (비용에 따른 라우팅)
    - 11. Goal Setting 의 MAX_ITERATIONS 처럼 "예산"을 종료 조건으로 쓰는 생각을 비용(달러)으로 넓힌 것이다.

원래 스케치와의 대응:
    - 원래 스케치는 OpenAI API(gpt-4o 분류 → gpt-4o-mini / o4-mini / gpt-4o 답변) + Google Custom Search 를 사용했다.
    - 여기서는 API 키 · 네트워크 없이 실행되도록 다음과 같이 바꿨다.
        분류 모델 : gpt-4o            → 규칙 기반 Fake 분류기 (경량 모델 가격으로 과금)
        답변 모델 : OpenAI 3종        → 같은 이름의 Fake 모델 3종 (모델별 가상 단가 · 추론 토큰 반영)
        웹 검색   : Google Custom Search → 코드 안의 FAKE_SEARCH_INDEX
    - 분류 → (검색) → 모델별 답변 구조는 그대로 두고, 예산 확인 · 다운그레이드 · 비용 장부를 추가했다.
    - 원래 스케치의 버그도 함께 고쳤다.
        · 시스템 메시지 문자열 사이의 쉼표 때문에 content 가 tuple 이 되던 문제
        · "simmple" 오타, 검색 결과 키 "item" / "itmes" 오타
        · generate_response / handle_prompt 가 internet_search 일 때만 값을 반환하던 문제
        · 분류 결과가 JSON 이 아니면 json.loads 에서 프로그램이 죽던 문제 (→ simple 로 폴백)
    - 실제 서비스에서는 Fake 모델 자리에 ChatOpenAI 등을, 토큰 추정 자리에 응답의 usage_metadata 를 넣으면 된다.

학습용이므로 실제 API 대신 Fake 모델과 Fake 검색 도구를 사용한다.
가격은 실제 단가의 비율만 흉내 낸 "가상 단가"이며, 차이가 잘 보이도록 크게 부풀렸다.
아래 예시 질문을 차례로 입력하면 (세션 예산 SESSION_BUDGET_USD 기준) 각 경로를 직접 확인할 수 있다.
    1) 호주의 수도는 어디야?                                → simple          → gpt-4o-mini
    2) 기차가 시속 80km로 2시간 30분 달리면 몇 km를 가?      → reasoning       → o4-mini (추론 토큰 과금)
    3) 오늘 서울 날씨 어때?                                 → internet_search → 검색 + gpt-4o
    4) 배트와 공이 합쳐 1100원이고 배트가 공보다 1000원 비싸면 공은 얼마야?
                                                            → reasoning       → 예산 부족 → gpt-4o-mini 로 다운그레이드
                                                                                (풀이 없이 답해 틀린 답이 나온다 = 품질 대가)
    5) 최신 AI 뉴스 알려줘                                  → internet_search → 예산 초과 → LLM 호출 없이 안내
`python 16-resource-aware-optimization.py --demo` 로 실행하면 위 예시를 차례로 자동 실행한다.
"""
import json
import math
import operator
import re
import sys
from typing import Annotated, Any, TypedDict

from langchain_core.language_models.chat_models import SimpleChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END


# ---------------------------------------------------------------------------
# 1. 설정 · 상수
# ---------------------------------------------------------------------------
# 모델 카탈로그: 1,000 토큰당 가상 단가(USD). 실제 단가의 비율만 흉내 내고 크게 부풀렸다.
#   reasoning=True 인 모델은 답변 전에 보이지 않는 "생각 토큰"을 만들고, 그것도 출력 토큰으로 과금된다.
MODEL_CATALOG = {
    "gpt-4o-mini": {"tier": "경량", "input_price": 0.15, "output_price": 0.60, "reasoning": False},
    "o4-mini": {"tier": "추론", "input_price": 1.10, "output_price": 4.40, "reasoning": True},
    "gpt-4o": {"tier": "고성능", "input_price": 2.50, "output_price": 10.00, "reasoning": False},
}

CATEGORIES = ("simple", "reasoning", "internet_search")

# 분류는 쉬운 작업이므로 가장 싼 모델에게 맡긴다. (원래 스케치는 gpt-4o 로 분류했다)
CLASSIFIER_MODEL = "gpt-4o-mini"

# 분류별로 "충분히 잘 하는 가장 싼 모델"
PREFERRED_MODEL = {
    "simple": "gpt-4o-mini",        # 단순 사실 질문 → 경량 모델로 충분
    "reasoning": "o4-mini",         # 계산 · 다단계 추론 → 추론 모델
    "internet_search": "gpt-4o",    # 검색 결과(긴 컨텍스트)를 읽고 종합 → 고성능 모델
}

# 예산이 부족할 때 낮춰 갈 순서. 마지막까지 안 되면 예산 초과로 처리한다.
DOWNGRADE_PATH = {
    "gpt-4o": ["gpt-4o-mini"],
    "o4-mini": ["gpt-4o-mini"],
    "gpt-4o-mini": [],
}

# 세션 예산(USD): 이 금액을 넘는 호출은 하지 않는다.
SESSION_BUDGET_USD = 1.75

# 토큰 추정: 실제로는 tiktoken 이나 응답의 usage_metadata 를 쓴다. 여기서는 글자 2개 ≈ 1토큰으로 어림잡는다.
CHARS_PER_TOKEN = 2
EXPECTED_OUTPUT_TOKENS = 40       # 호출 전 예상 비용 계산에 쓰는 답변 길이
REASONING_TOKEN_MULTIPLIER = 4    # 추론 모델의 생각 토큰 = 보이는 답변 토큰 × 이 값
SEARCH_CONTEXT_TOKENS = 80        # 호출 전에는 검색 결과 길이를 모르므로 이만큼으로 어림잡는다

# 검색 도구: 호출당 고정 비용 (실제 검색 API 도 호출 수로 과금한다)
SEARCH_COST_USD = 0.05
SEARCH_NUM_RESULTS = 1

# 분류 지시문: 출력이 분기 조건이 되므로 JSON 한 줄만 내도록 엄격하게 지시한다. ({{ }} 는 템플릿 이스케이프)
CLASSIFIER_SYSTEM_PROMPT = """당신은 사용자 질문을 분석해 아래 세 가지 중 하나로만 분류하는 분류기입니다.
- simple          : 추론이나 최신 정보가 필요 없는 단순 사실 질문
- reasoning       : 논리 · 수학 · 여러 단계의 추론이 필요한 질문
- internet_search : 오늘 · 최신 · 현재 등 학습 데이터에 없는 정보가 필요한 질문
반드시 다음과 같은 JSON 한 줄로만 답하세요: {{"classification": "simple"}}"""

# 답변 프롬프트: internet_search 일 때만 검색 결과를 컨텍스트로 붙인다.
SEARCH_ANSWER_TEMPLATE = """아래 [검색 결과] 를 근거로 [질문] 에 답하세요.

[검색 결과]
{search_context}

[질문]
{prompt}"""

# 웹 검색 도구가 돌려줄 가상 검색 결과 (원래 스케치의 Google Custom Search 역할)
FAKE_SEARCH_INDEX = {
    "날씨": [
        {
            "title": "서울 오늘 날씨 - 가상 기상청",
            "snippet": "서울은 오늘 대체로 맑고 낮 최고 기온은 12도, 오후부터 바람이 강해지겠습니다.",
            "link": "https://weather.example.com/seoul",
        },
    ],
    "뉴스": [
        {
            "title": "이번 주 AI 뉴스 요약 - 가상 테크 뉴스",
            "snippet": "여러 기업이 비용을 줄이기 위해 질문 난이도에 따라 모델을 나눠 쓰는 라우팅을 도입하고 있습니다.",
            "link": "https://news.example.com/ai-weekly",
        },
    ],
}

# Fake 모델이 답할 수 있는 질문. 추론 모델은 steps(풀이)를 거쳐 answer 를 내고,
# 추론 모델이 아니면 quick_answer(풀이 없이 직감으로 낸 답)가 있으면 그것을 낸다.
FAKE_KNOWLEDGE = [
    {
        "keywords": ["호주", "수도"],
        "answer": "호주의 수도는 캔버라(Canberra)입니다. 시드니가 아닙니다.",
    },
    {
        "keywords": ["기차", "시속"],
        "steps": "2시간 30분 = 2.5시간, 거리 = 속력 × 시간 = 80 × 2.5 = 200",
        "answer": "200km 를 갑니다.",
        "quick_answer": "약 200km 정도 갑니다.",
    },
    {
        "keywords": ["배트", "공"],
        "steps": "공 = x, 배트 = x + 1000 → x + (x + 1000) = 1100 → 2x = 100 → x = 50",
        "answer": "공은 50원입니다.",
        "quick_answer": "공은 100원입니다.",   # 직감으로 내는 흔한 오답 (1100 - 1000)
    },
]

# 분류기 규칙: 실제 LLM 분류기를 흉내 낸다.
INTERNET_KEYWORDS = ["오늘", "최신", "현재", "요즘", "지금", "뉴스", "날씨"]
REASONING_KEYWORDS = ["몇", "얼마", "계산", "증명", "만약"]

BUDGET_EXCEEDED_MESSAGE = (
    "죄송합니다. 이번 세션의 예산을 모두 사용해 더 이상 모델을 호출할 수 없습니다. "
    "예산을 늘리거나 새 세션에서 다시 질문해 주세요."
)

DEMO_PROMPTS = [
    "호주의 수도는 어디야?",
    "기차가 시속 80km로 2시간 30분 달리면 몇 km를 가?",
    "오늘 서울 날씨 어때?",
    "배트와 공이 합쳐 1100원이고 배트가 공보다 1000원 비싸면 공은 얼마야?",
    "최신 AI 뉴스 알려줘",
]


# ---------------------------------------------------------------------------
# 2. 상태(State) 정의
# ---------------------------------------------------------------------------
class OptimizerState(TypedDict):
    prompt: str                           # 사용자 질문
    classification: str                   # simple / reasoning / internet_search
    model: str | None                     # 선택된 모델 (None = 예산 초과)
    downgraded: bool                      # 예산 때문에 선호 모델보다 싼 모델로 낮췄는지
    search_results: list[dict]            # 웹 검색 결과 (internet_search 일 때만)
    answer: str                           # 최종 답변
    cost: Annotated[float, operator.add]  # 이번 요청의 비용. 노드마다 돌려준 값이 덮어쓰이지 않고 더해진다


# ---------------------------------------------------------------------------
# 3. 비용 장부 정의
#    세션 전체의 예산 · 지출 · 호출 기록을 관리한다. 여러 질문에 걸쳐 유지되므로 그래프 상태가 아니라 객체로 둔다.
# ---------------------------------------------------------------------------
class UsageLedger:
    def __init__(self, budget: float):
        self.budget = budget
        self.spent = 0.0
        self.baseline = 0.0               # 라우팅 없이 항상 가장 비싼 모델을 썼다면 들었을 비용
        self.calls: dict[str, int] = {}   # 항목(모델 · 도구)별 호출 수

    def remaining(self) -> float:
        return self.budget - self.spent

    def charge(self, item: str, cost: float, baseline_cost: float | None = None) -> None:
        self.spent += cost
        self.baseline += cost if baseline_cost is None else baseline_cost
        self.calls[item] = self.calls.get(item, 0) + 1


ledger = UsageLedger(SESSION_BUDGET_USD)


# ---------------------------------------------------------------------------
# 4. 도구 정의
# ---------------------------------------------------------------------------
def web_search(query: str, num_results: int = SEARCH_NUM_RESULTS) -> list[dict]:
    """웹 검색을 시뮬레이션한다. 질문에 포함된 키워드의 가상 검색 결과를 돌려준다."""
    for keyword, results in FAKE_SEARCH_INDEX.items():
        if keyword in query:
            return results[:num_results]
    return []


# ---------------------------------------------------------------------------
# 5. Fake 모델 정의
#    실제 서비스에서는 이 자리에 ChatOpenAI(model="gpt-4o-mini") 등을 넣으면 된다.
# ---------------------------------------------------------------------------
class FakeClassifierLLM(SimpleChatModel):
    """키워드 규칙으로 질문을 분류하고, 실제 LLM 처럼 JSON 문자열로 답한다."""

    @property
    def _llm_type(self) -> str:
        return "fake-classifier-llm"

    def _call(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> str:
        prompt = messages[-1].content

        if any(keyword in prompt for keyword in INTERNET_KEYWORDS):
            classification = "internet_search"
        elif re.search(r"\d", prompt) and any(keyword in prompt for keyword in REASONING_KEYWORDS):
            classification = "reasoning"
        else:
            classification = "simple"

        return json.dumps({"classification": classification})


class FakeTieredLLM(SimpleChatModel):
    """모델 등급(model_name)에 따라 다르게 답한다. 추론 모델만 풀이를 거쳐 정답을 낸다."""
    model_name: str

    @property
    def _llm_type(self) -> str:
        return f"fake-{self.model_name}"

    def _call(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> str:
        prompt = messages[-1].content

        # 검색 결과가 붙은 프롬프트: 첫 번째 검색 결과를 근거로 답한다.
        if "[검색 결과]" in prompt:
            context = prompt.split("[검색 결과]\n", 1)[1].split("\n\n[질문]", 1)[0]
            if context.startswith("검색 결과 없음"):
                return "검색 결과에서 관련 정보를 찾지 못했습니다."
            snippet = re.search(r"Snippet: (.+)", context).group(1)
            link = re.search(r"Link: (.+)", context).group(1)
            return f"검색 결과에 따르면, {snippet} (출처: {link})"

        is_reasoning_model = MODEL_CATALOG[self.model_name]["reasoning"]
        for entry in FAKE_KNOWLEDGE:
            if not all(keyword in prompt for keyword in entry["keywords"]):
                continue
            if is_reasoning_model and "steps" in entry:
                return f"풀이: {entry['steps']} → 답: {entry['answer']}"
            return entry.get("quick_answer", entry["answer"])

        return f"(학습용 Fake 모델) '{prompt}' 에 대한 답변은 준비되어 있지 않습니다."


classifier_llm = FakeClassifierLLM()
answer_llms = {name: FakeTieredLLM(model_name=name) for name in MODEL_CATALOG}

# 분류 체인: 질문 → 경량 모델 → JSON 문자열
classifier_chain = (
    ChatPromptTemplate.from_messages([
        ("system", CLASSIFIER_SYSTEM_PROMPT),
        ("user", "{prompt}"),
    ])
    | classifier_llm
    | StrOutputParser()
)


# ---------------------------------------------------------------------------
# 6. 헬퍼 함수
# ---------------------------------------------------------------------------
def estimate_tokens(text: str) -> int:
    """글자 수로 토큰 수를 어림잡는다. (실제로는 tiktoken 등 모델의 토크나이저를 쓴다)"""
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


def token_cost(model: str, input_tokens: int, output_tokens: int) -> float:
    """토큰 수와 모델 단가로 비용(USD)을 계산한다."""
    prices = MODEL_CATALOG[model]
    return (input_tokens * prices["input_price"] + output_tokens * prices["output_price"]) / 1000


def billed_output_tokens(model: str, visible_tokens: int) -> int:
    """출력 토큰 과금량. 추론 모델은 보이지 않는 생각 토큰까지 더해진다."""
    if MODEL_CATALOG[model]["reasoning"]:
        return visible_tokens * (1 + REASONING_TOKEN_MULTIPLIER)
    return visible_tokens


def estimate_request_cost(model: str, prompt: str, needs_search: bool) -> float:
    """[O2] 호출 전에 예상 비용을 계산한다. 검색이 필요하면 검색 비용과 검색 컨텍스트 토큰을 더한다."""
    input_tokens = estimate_tokens(prompt)
    if needs_search:
        input_tokens += SEARCH_CONTEXT_TOKENS

    output_tokens = billed_output_tokens(model, EXPECTED_OUTPUT_TOKENS)
    cost = token_cost(model, input_tokens, output_tokens)

    if needs_search:
        cost += SEARCH_COST_USD
    return cost


def parse_classification(reply: str) -> str:
    """분류기 응답(JSON)을 파싱한다. 형식이 틀리면 프로그램을 멈추지 않고 가장 싼 경로(simple)로 보낸다."""
    try:
        classification = json.loads(reply)["classification"]
    except (json.JSONDecodeError, KeyError, TypeError):
        print(f"    ! 분류 결과를 해석할 수 없음: {reply!r} → simple 로 처리")
        return "simple"

    if classification not in CATEGORIES:
        print(f"    ! 알 수 없는 분류: {classification!r} → simple 로 처리")
        return "simple"
    return classification


def format_search_context(search_results: list[dict]) -> str:
    """검색 결과를 답변 프롬프트의 {search_context} 에 넣을 문자열로 만든다."""
    if not search_results:
        return "검색 결과 없음"

    return "\n".join(
        f"Title: {item['title']}\nSnippet: {item['snippet']}\nLink: {item['link']}"
        for item in search_results
    )


# ---------------------------------------------------------------------------
# 7. 노드 정의
# ---------------------------------------------------------------------------
def classify_node(state: OptimizerState) -> dict:
    """[O1] 경량 모델로 질문을 분류한다. 분류 호출의 비용도 장부에 기록한다."""
    print(f"\n[O1] classify: {CLASSIFIER_MODEL} 로 질문 분류")

    reply = classifier_chain.invoke({"prompt": state["prompt"]})
    classification = parse_classification(reply)

    input_tokens = estimate_tokens(CLASSIFIER_SYSTEM_PROMPT + state["prompt"])
    cost = token_cost(CLASSIFIER_MODEL, input_tokens, estimate_tokens(reply))
    ledger.charge(CLASSIFIER_MODEL, cost, baseline_cost=0.0)   # 라우팅을 안 하면 분류 호출도 없다

    print(f"    → {reply} (비용 ${cost:.4f})")
    return {"classification": classification, "cost": cost}


def select_model_node(state: OptimizerState) -> dict:
    """[O2] 선호 모델부터 예상 비용을 남은 예산과 비교하고, 부족하면 더 싼 모델로 낮춘다.
    예상 비용은 어림값이므로 실제 비용과 조금 다를 수 있다. (그래서 예산에 여유를 두는 것이 좋다)
    """
    print(f"\n[O2] select_model: 남은 예산 ${ledger.remaining():.4f}")

    classification = state["classification"]
    preferred = PREFERRED_MODEL[classification]
    needs_search = classification == "internet_search"

    for model in [preferred] + DOWNGRADE_PATH[preferred]:
        estimate = estimate_request_cost(model, state["prompt"], needs_search)
        fits = estimate <= ledger.remaining()

        mark = "✓" if fits else "✗"
        tier = MODEL_CATALOG[model]["tier"]
        print(f"    {mark} {model:<12} ({tier}) 예상 비용 ${estimate:.4f}")

        if fits:
            downgraded = model != preferred
            if downgraded:
                print(f"    → 예산 부족: {preferred} 대신 {model} 로 다운그레이드")
            else:
                print(f"    → {model} 선택")
            return {"model": model, "downgraded": downgraded}

    print("    → 가장 싼 모델로도 예산 부족")
    return {"model": None, "downgraded": False}


def search_node(state: OptimizerState) -> dict:
    """[O3] 최신 정보가 필요한 질문에만 웹 검색 도구를 호출한다. 검색도 비용이 든다."""
    print("\n[O3] search: 웹 검색 도구 호출")

    results = web_search(state["prompt"])
    ledger.charge("web_search", SEARCH_COST_USD)

    for item in results:
        print(f"    - {item['title']} | {item['link']}")
    print(f"    → 검색 결과 {len(results)}개 (비용 ${SEARCH_COST_USD:.4f})")
    return {"search_results": results, "cost": SEARCH_COST_USD}


def generate_node(state: OptimizerState) -> dict:
    """[O4] 선택된 모델로 답변을 생성하고, 실제 토큰 수로 비용을 계산해 장부에 기록한다."""
    model = state["model"]
    print(f"\n[O4] generate: {model} 로 답변 생성")

    if state["classification"] == "internet_search":
        full_prompt = SEARCH_ANSWER_TEMPLATE.format(
            search_context=format_search_context(state["search_results"]),
            prompt=state["prompt"],
        )
    else:
        full_prompt = state["prompt"]

    answer = answer_llms[model].invoke([HumanMessage(content=full_prompt)]).content

    input_tokens = estimate_tokens(full_prompt)
    visible_tokens = estimate_tokens(answer)
    output_tokens = billed_output_tokens(model, visible_tokens)
    cost = token_cost(model, input_tokens, output_tokens)

    # 비교용: 같은 입출력을 카탈로그에서 가장 비싼 모델로 처리했다면 들었을 비용
    baseline_cost = max(
        token_cost(name, input_tokens, billed_output_tokens(name, visible_tokens))
        for name in MODEL_CATALOG
    )
    ledger.charge(model, cost, baseline_cost)

    hidden_tokens = output_tokens - visible_tokens
    print(f"    입력 {input_tokens} 토큰 · 출력 {visible_tokens} 토큰"
          + (f" + 생각 {hidden_tokens} 토큰" if hidden_tokens else "")
          + f" → 비용 ${cost:.4f}")
    return {"answer": answer, "cost": cost}


def budget_exceeded_node(_state: OptimizerState) -> dict:
    """[O5] 예산이 모자라면 LLM 을 부르지 않고 안내 메시지를 돌려준다."""
    print("\n[O5] budget_exceeded: 모델 호출 없이 예산 초과 안내")
    return {"answer": BUDGET_EXCEEDED_MESSAGE}


def route_after_select(state: OptimizerState) -> str:
    """예산 초과면 안내, 최신 정보가 필요하면 검색, 그 외에는 바로 답변으로 보낸다."""
    if state["model"] is None:
        return "budget_exceeded"
    if state["classification"] == "internet_search":
        return "search"
    return "generate"


# ---------------------------------------------------------------------------
# 8. 그래프 구성
#    START → classify → select_model ─┬─ (internet_search) → search → generate → END
#                                     ├─ (simple / reasoning) ──────→ generate → END
#                                     └─ (예산 초과) → budget_exceeded ────────→ END
# ---------------------------------------------------------------------------
graph_builder = StateGraph(OptimizerState)

graph_builder.add_node("classify", classify_node)
graph_builder.add_node("select_model", select_model_node)
graph_builder.add_node("search", search_node)
graph_builder.add_node("generate", generate_node)
graph_builder.add_node("budget_exceeded", budget_exceeded_node)

graph_builder.add_edge(START, "classify")
graph_builder.add_edge("classify", "select_model")
graph_builder.add_conditional_edges(
    "select_model",
    route_after_select,
    {
        "search": "search",                     # 최신 정보가 필요할 때만 검색 비용을 쓴다
        "generate": "generate",                 # 검색 없이 바로 답변
        "budget_exceeded": "budget_exceeded",   # 예산 초과 → LLM 호출 없음
    },
)
graph_builder.add_edge("search", "generate")
graph_builder.add_edge("generate", END)
graph_builder.add_edge("budget_exceeded", END)

optimizer_agent = graph_builder.compile()


# ---------------------------------------------------------------------------
# 9. 실행
# ---------------------------------------------------------------------------
def print_model_catalog() -> None:
    """사용할 수 있는 모델과 가상 단가, 세션 예산을 보여준다."""
    print(f"세션 예산: ${SESSION_BUDGET_USD:.2f} (1,000 토큰당 가상 단가)")
    for name, info in MODEL_CATALOG.items():
        reasoning = " · 생각 토큰 과금" if info["reasoning"] else ""
        print(f"    {name:<12} ({info['tier']}) 입력 ${info['input_price']:.2f} / "
              f"출력 ${info['output_price']:.2f}{reasoning}")
    print(f"    web_search   (도구) 호출당 ${SEARCH_COST_USD:.2f}")


def handle_prompt(prompt: str) -> None:
    print(f"\n[M1] 질문: {prompt}")

    initial_state = {
        "prompt": prompt,
        "classification": "",
        "model": None,
        "downgraded": False,
        "search_results": [],
        "answer": "",
        "cost": 0.0,
    }
    final_state = optimizer_agent.invoke(initial_state)

    model = final_state["model"] or "(호출 안 함)"
    if final_state["downgraded"]:
        model += " (다운그레이드)"

    print(f"\n[M2] 분류: {final_state['classification']} | 모델: {model}")
    print(f"     답변: {final_state['answer']}")
    print(f"     이번 요청 비용 ${final_state['cost']:.4f} | 남은 예산 ${ledger.remaining():.4f}")


def print_usage_summary() -> None:
    """[M3] 세션 전체 비용을 요약하고, 항상 가장 비싼 모델로 처리했을 때와 비교한다."""
    print("\n[M3] 세션 비용 요약")
    for item, count in ledger.calls.items():
        print(f"    {item:<12} {count}회")

    saved = ledger.baseline - ledger.spent
    print(f"    총비용 ${ledger.spent:.4f} / 예산 ${ledger.budget:.2f}")
    print(f"    라우팅 없이 항상 가장 비싼 모델을 썼다면 ${ledger.baseline:.4f} → ${saved:.4f} 절감")


def main() -> None:
    print("## Resource-Aware Optimization 비용 인식 Q&A 에이전트 실행 ##\n")
    print_model_catalog()

    if "--demo" in sys.argv:
        for prompt in DEMO_PROMPTS:
            print("\n" + "=" * 80)
            handle_prompt(prompt)
        print("\n" + "=" * 80)
        print_usage_summary()
        return

    print("\n질문하세요. 난이도에 따라 모델을 골라 답합니다. (종료: q)")
    print("예시:\n    " + "\n    ".join(DEMO_PROMPTS))

    while True:
        try:
            prompt = input("\n질문> ").strip()
        except (EOFError, KeyboardInterrupt):    # Ctrl+D / Ctrl+C 도 오류 없이 종료
            print()
            break

        if prompt.lower() in {"q", "quit", "exit"}:
            break
        if not prompt:
            continue
        handle_prompt(prompt)

    print_usage_summary()
    print("에이전트를 종료합니다.")


if __name__ == "__main__":
    main()
