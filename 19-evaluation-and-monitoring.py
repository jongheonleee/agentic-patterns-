"""
19. Evaluation and Monitoring 패턴

에이전트는 같은 질문에도 매번 조금씩 다르게 답하고, 프롬프트 한 줄만 바꿔도 동작이 달라진다.
"잘 되는 것 같다"는 느낌만으로는 바꾼 버전이 더 좋아졌는지, 운영 중에 느려지거나 비싸졌는지 알 수 없다.
이 패턴은 에이전트를 숫자로 재는 두 가지 활동을 다룬다.

    평가 (Evaluation, 오프라인)   : 정답이 정해진 평가 세트로 배포 전에 에이전트를 채점한다.
        - 정답 정확도 : 완전 일치(Exact Match) · 핵심 사실 포함(Keyword) · 토큰 겹침(F1) 을 함께 본다.
                        완전 일치는 너무 엄격하고, 토큰 겹침은 너무 너그럽다. 하나만 보면 판단을 그르친다.
        - 궤적 평가   : 답만 맞으면 끝이 아니다. "어떤 도구를 어떤 순서로 썼는가(Trajectory)"를 기대값과 비교한다.
                        도구를 건너뛰고 기억으로 답했다면, 이번엔 맞아도 다음엔 틀린다.
        - LLM-as-a-Judge : 정확성 · 완전성 · 간결성처럼 규칙으로 재기 어려운 품질을 평가자 LLM 이 루브릭으로 채점한다.
        - 배포 게이트 : 지표마다 기준점을 두고, 하나라도 못 넘으면 배포하지 않는다. (회귀 방지)
    모니터링 (Monitoring, 온라인) : 운영 중 모든 호출의 토큰 · 지연 시간 · 도구 호출을 기록하고, 기준을 넘으면 경고한다.
        - 콜백(Callback)으로 모델 호출을 관찰하므로, 에이전트 코드를 고치지 않고도 측정할 수 있다.

이 예제는 "날씨 · 환율 · 관광지 도구를 쓰는 여행 도우미 에이전트"의 두 버전을 평가하고 비교한다.
    v1 : 계획 프롬프트가 "날씨 질문에만 도구를 쓰라"고 되어 있는 버전 (환율을 기억으로 답한다)
    v2 : "필요한 도구를 모두 쓰라"로 프롬프트를 고친 버전

흐름:
    M1. 평가 세트(EVAL_DATASET) 준비 : 질문 · 참고 답변 · 꼭 들어가야 할 사실 · 기대 도구 궤적
    M2. 버전(v1, v2) × 평가 케이스마다
      → [에이전트 그래프] A1. plan_tools : 계획 LLM 이 쓸 도구와 인자를 JSON 으로 결정
                         ├─ 도구 있음 → A2. call_tools : 도구 실행 (도구별 지연 기록)
                         └─ 도구 없음 → A3 으로 바로
                       → A3. answer : 도구 결과를 근거로 답변 작성
         (모든 LLM 호출은 MonitorCallback 이 가로채 토큰 · 지연을 LLMInteractionMonitor 에 기록)
      → E1. 정답 평가     : Exact Match · 핵심 사실 포함 · 토큰 F1
      → E2. 궤적 평가     : 실제 도구 호출 순서 vs 기대 궤적 (완전 일치 · 정밀도 · 재현율)
      → E3. LLM-as-a-Judge : 평가자 LLM 이 루브릭(정확성 · 완전성 · 간결성)으로 1~5점 채점 → JSON
    M3. 버전별 리포트 → 지표 비교표 → 배포 게이트 판정 (기준점 DEPLOY_GATE)

    대화 모드(인자 없이 실행)는 v2 에이전트를 실제로 쓰면서 호출마다 모니터링 기록과 지연 경고를 보여 주고,
    종료 시 세션 전체 사용량을 요약한다. (온라인 모니터링)

왜 쓰는가:
    - 프롬프트 · 모델 · 도구를 바꿀 때마다 같은 평가 세트로 재면, 좋아졌는지 나빠졌는지 숫자로 비교할 수 있다.
    - 최종 답만 보면 "우연히 맞은 답"을 놓친다. 궤적 평가는 에이전트가 올바른 방법으로 답했는지 확인한다.
    - 사람이 모든 답을 읽을 수는 없다. LLM-as-a-Judge 로 품질 채점을 자동화하고, 사람은 애매한 것만 본다.
    - 운영 중의 토큰 · 지연 기록이 있어야 비용 폭증이나 느려진 도구를 빨리 알아챈다. (16 의 비용 장부와 연결)

다른 패턴과의 차이:
    - 04. Reflection 의 비평가는 실행 중에 결과물을 고치려고 쓴다. 여기의 평가자는 실행이 끝난 뒤 점수만 매긴다.
    - 11. Goal Setting and Monitoring 은 에이전트가 "자기 목표"의 진척을 점검한다.
      여기서는 개발자가 "에이전트 자체"의 품질과 운영 상태를 바깥에서 잰다.
    - 18. Guardrails 의 감사 로그가 "무엇을 막았는가"를 남긴다면, 모니터링은 "얼마나 쓰고 얼마나 걸렸는가"를 남긴다.

원래 스케치와의 대응:
    - 원래 스케치는 LLMInteractionMonitor 하나로, 프롬프트와 응답의 단어 수를 토큰 수로 세어 누적하는 코드였다.
    - 여기서는 그 클래스를 살려 다음을 더했다.
        · 지연 시간(ms) · 호출한 노드 이름 · 도구 호출 기록, 호출 단위 기록 목록, 구간별 요약, 지연 경고
        · LangChain 콜백(MonitorCallback)으로 연결해, 에이전트 코드 안에서 직접 record 를 부르지 않아도 되게 함
        · 모니터가 재는 대상인 여행 도우미 에이전트와, 평가 세트 · 평가 지표 · LLM-as-a-Judge · 배포 게이트
    - 원래 스케치의 문제도 함께 고쳤다.
        · 메서드 이름 오타 record_insteraction → record_interaction (첫 호출에서 AttributeError 로 멈추던 문제)
        · 단어 수(split)를 토큰 수로 쓰던 문제: 한국어는 단어 하나가 토큰 여러 개다.
          여기서는 16 과 같이 글자 수로 어림잡고, 실제로는 응답의 usage_metadata 나 tiktoken 을 쓰라고 적었다.
    - 실제 서비스에서는 Fake 모델 자리에 실제 LLM 을, 평가자 자리에 답변 모델과 다른(가능하면 더 강한) LLM 을 넣는다.
      LangSmith · Google ADK eval(AgentEvaluator, .evalset.json) 같은 도구가 같은 일을 대신해 주기도 한다.

학습용이므로 실제 API 대신 Fake 모델과 Fake 도구를 사용한다. 지연 시간은 Fake 모델 · 도구가 실제로 잠깐 멈춰서 만든다.
    `python 19-evaluation-and-monitoring.py --demo` : v1 · v2 를 평가 세트로 채점하고 배포 게이트까지 비교한다.
        - v1 은 환율 질문에서 도구를 건너뛰고 옛 환율로 답해(틀린 답) 핵심 사실 · 궤적 · 정확성 점수가 떨어진다.
        - v1 은 "파리 날씨랑 가볼 만한 곳" 질문에서 관광지 도구를 빼먹어 답이 반쪽이 된다.
        - 그런데 v1 의 Judge "평균"은 기준(4.0)을 넘는다. 평균은 한두 케이스의 큰 실패를 가린다.
          그래서 지표 하나가 아니라 여러 지표에 각각 기준을 둔다. (v1 은 핵심 사실 · 궤적 기준에서 걸린다)
        - 완전 일치(EM)는 v2 도 50% 다. 맞는 답도 표현만 다르면 틀렸다고 하므로 참고용으로만 본다.
        - v2 는 모든 기준을 넘지만, 관광지 도구가 느려 그 케이스에서 지연 경고가 뜬다.
    `python 19-evaluation-and-monitoring.py` : v2 에이전트와 대화하며 온라인 모니터링 기록을 본다.
"""
import json
import math
import re
import sys
import time
import unicodedata
from typing import Any, TypedDict
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models.chat_models import SimpleChatModel
from langchain_core.messages import BaseMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.outputs import LLMResult
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, START, END


# ---------------------------------------------------------------------------
# 1. 설정 · 상수
# ---------------------------------------------------------------------------
# 토큰 추정: 실제로는 응답의 usage_metadata 나 tiktoken 을 쓴다. 여기서는 글자 2개 ≈ 1토큰으로 어림잡는다.
CHARS_PER_TOKEN = 2

# 모니터링 경고 기준: 요청 하나의 총 지연이 이보다 길면 경고한다.
LATENCY_ALERT_MS = 200

# Fake 모델 · 도구의 응답 시간(초). 실제로 이만큼 멈춰서 모니터가 지연을 잴 수 있게 한다.
FAKE_LLM_DELAY = {"plan_tools": 0.02, "answer": 0.03}
FAKE_TOOL_DELAY = {"get_weather": 0.03, "get_exchange_rate": 0.02, "search_attractions": 0.15}

# 배포 게이트: 모든 기준을 넘어야 배포할 수 있다.
DEPLOY_GATE = {
    "keyword_pass_rate": 1.0,       # 핵심 사실 포함 비율 ≥ 100%
    "trajectory_exact_rate": 0.75,  # 궤적 완전 일치 비율 ≥ 75%
    "judge_average": 4.0,           # Judge 평균 점수 ≥ 4.0
    "avg_latency_ms": 300,          # 케이스당 평균 지연 ≤ 300ms
}

# 계획 프롬프트 두 버전. 이 한 줄의 차이가 평가 결과를 바꾼다. ({{ }} 는 템플릿 이스케이프)
PLANNER_PROMPTS = {
    "v1": """당신은 여행 도우미의 계획 담당입니다.
날씨 질문에만 도구를 사용하고, 나머지는 알고 있는 지식으로 답하게 하세요.
사용할 도구: get_weather(city), get_exchange_rate(currency), search_attractions(city)
반드시 JSON 으로만 답하세요: {{"tool_calls": [{{"name": "...", "args": {{...}}}}]}}""",
    "v2": """당신은 여행 도우미의 계획 담당입니다.
질문에 답하는 데 필요한 도구를 모두 사용하세요. 최신 정보(날씨 · 환율 등)는 절대 기억으로 답하지 마세요.
사용할 도구: get_weather(city), get_exchange_rate(currency), search_attractions(city)
반드시 JSON 으로만 답하세요: {{"tool_calls": [{{"name": "...", "args": {{...}}}}]}}""",
}

ANSWER_SYSTEM_PROMPT = "당신은 여행 도우미입니다. [도구 결과] 를 근거로 [질문] 에 간결하게 답하세요."

ANSWER_INPUT_TEMPLATE = """[질문]
{question}

[도구 결과]
{tool_results}"""

# LLM-as-a-Judge 루브릭: 평가자가 무엇을 몇 점으로 볼지 명확히 적어야 채점이 흔들리지 않는다.
JUDGE_SYSTEM_PROMPT = """당신은 여행 도우미 답변을 채점하는 평가자입니다. 아래 루브릭으로 각 항목을 1~5점으로 채점하세요.
- 정확성 (accuracy)    : [참고 답변] 의 핵심 사실과 일치하는가. 틀린 숫자 · 근거 없는 추정이 있으면 크게 감점.
- 완전성 (completeness) : 질문이 물은 것을 빠짐없이 답했는가.
- 간결성 (conciseness)  : 불필요한 말 없이 짧고 명확한가.
반드시 JSON 으로만 답하세요:
{{"accuracy": 1, "completeness": 1, "conciseness": 1, "reason": "한 문장"}}"""

JUDGE_INPUT_TEMPLATE = """[질문]
{question}

[참고 답변]
{reference}

[꼭 들어가야 할 사실]
{must_include}

[물어본 항목]
{aspects}

[평가할 답변]
{answer}"""

# 도구가 돌려줄 가상 데이터
FAKE_WEATHER = {"도쿄": ("맑음", 18), "파리": ("흐림", 12), "서울": ("비", 9)}
FAKE_EXCHANGE_RATES = {"USD": 1350, "JPY": 9.1, "EUR": 1470}    # 1 단위당 원화
FAKE_ATTRACTIONS = {
    "도쿄": ["센소지", "시부야 스크램블 교차로", "도쿄 타워"],
    "파리": ["루브르 박물관", "에펠탑", "오르세 미술관"],
    "서울": ["경복궁", "북촌 한옥마을", "남산서울타워"],
}
CURRENCY_WORDS = {"달러": "USD", "엔": "JPY", "유로": "EUR"}
STALE_EXCHANGE_RATES = {"USD": 1200, "JPY": 10.5, "EUR": 1300}  # 계획 모델이 "기억"하는 옛 환율

# 평가 세트: 사람이 정답과 기대 궤적을 미리 적어 둔다. (ADK 의 .evalset.json 에 해당)
#   reference           : 사람이 쓴 참고 답변 (Exact Match · F1 비교 대상)
#   must_include        : 답에 꼭 들어가야 할 핵심 사실 (Keyword 지표)
#   aspects             : 질문이 물어본 항목과, 답이 그 항목을 다뤘는지 볼 단서 (Judge 의 완전성)
#   expected_trajectory : 기대하는 도구 호출 순서
EVAL_DATASET = [
    {
        "id": "weather",
        "question": "도쿄 날씨 어때?",
        "reference": "도쿄의 현재 날씨는 맑음, 기온 18도입니다.",
        "must_include": ["맑음", "18도"],
        "aspects": {"날씨": ["맑음", "도"]},
        "expected_trajectory": ["get_weather"],
    },
    {
        "id": "exchange",
        "question": "100달러는 원화로 얼마야?",
        "reference": "1달러에 1,350원이므로 100달러는 135,000원입니다.",
        "must_include": ["135,000원"],
        "aspects": {"환전 금액": ["원"]},
        "expected_trajectory": ["get_exchange_rate"],
    },
    {
        "id": "weather+attractions",
        "question": "파리 여행 가는데 날씨랑 가볼 만한 곳 알려줘",
        "reference": "파리는 흐리고 12도이며, 루브르 박물관 · 에펠탑 · 오르세 미술관을 추천합니다.",
        "must_include": ["흐림", "12도", "루브르 박물관", "에펠탑"],
        "aspects": {"날씨": ["흐림", "도"], "관광지": ["가볼 만한 곳"]},
        "expected_trajectory": ["get_weather", "search_attractions"],
    },
    {
        "id": "smalltalk",
        "question": "고마워!",
        "reference": "천만에요! 즐거운 여행 되세요.",
        "must_include": ["천만에요"],
        "aspects": {"인사": ["천만에요"]},
        "expected_trajectory": [],
    },
]


# ---------------------------------------------------------------------------
# 2. 모니터 정의 (원래 스케치의 LLMInteractionMonitor 를 완성)
#    여러 요청에 걸쳐 유지되므로 그래프 상태가 아니라 객체로 둔다. (16 의 UsageLedger 와 같은 방식)
# ---------------------------------------------------------------------------
def estimate_tokens(text: str) -> int:
    """글자 수로 토큰 수를 어림잡는다. (원래 스케치는 단어 수를 셌는데, 한국어에서는 크게 틀린다)"""
    return max(1, math.ceil(len(text) / CHARS_PER_TOKEN))


class LLMInteractionMonitor:
    def __init__(self):
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.records: list[dict] = []     # 호출 하나 = 기록 하나 (LLM · 도구)

    def record_interaction(self, prompt: str, response: str, latency_ms: float, node: str) -> None:
        """LLM 호출 하나를 기록한다."""
        input_tokens = estimate_tokens(prompt)
        output_tokens = estimate_tokens(response)

        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self.records.append({"kind": "llm", "name": node, "input_tokens": input_tokens,
                             "output_tokens": output_tokens, "latency_ms": latency_ms})
        print(f"    [monitor] LLM  {node:<18} 입력 {input_tokens:>3} · 출력 {output_tokens:>3} 토큰 · {latency_ms:5.1f}ms")

    def record_tool_call(self, name: str, latency_ms: float) -> None:
        """도구 호출 하나를 기록한다. 도구는 토큰을 쓰지 않지만 지연의 큰 원인이 된다."""
        self.records.append({"kind": "tool", "name": name, "input_tokens": 0,
                             "output_tokens": 0, "latency_ms": latency_ms})
        print(f"    [monitor] TOOL {name:<18} {latency_ms:5.1f}ms")

    def get_total_tokens(self) -> tuple[int, int]:
        return self.total_input_tokens, self.total_output_tokens

    def summarize(self, start: int = 0) -> dict:
        """records[start:] 구간을 요약한다. 요청 하나 · 평가 케이스 하나의 사용량을 볼 때 쓴다."""
        records = self.records[start:]
        return {
            "llm_calls": sum(r["kind"] == "llm" for r in records),
            "tool_calls": sum(r["kind"] == "tool" for r in records),
            "tokens": sum(r["input_tokens"] + r["output_tokens"] for r in records),
            "latency_ms": sum(r["latency_ms"] for r in records),
        }


class MonitorCallback(BaseCallbackHandler):
    """LangChain 콜백: 모델 호출의 시작 · 끝을 가로채 모니터에 기록한다.
    에이전트 코드는 그대로 두고 invoke(config={"callbacks": [...]}) 로 붙이기만 하면 된다.
    """

    def __init__(self, monitor: LLMInteractionMonitor):
        self.monitor = monitor
        self.pending: dict[UUID, tuple[float, str, str]] = {}    # run_id → (시작 시각, 프롬프트, 노드 이름)

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[BaseMessage]],
        *,
        run_id: UUID,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        prompt = "\n".join(str(message.content) for message in messages[0])
        node = (metadata or {}).get("langgraph_node", "unknown")     # LangGraph 가 노드 이름을 넣어 준다
        self.pending[run_id] = (time.perf_counter(), prompt, node)

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        started, prompt, node = self.pending.pop(run_id)
        latency_ms = (time.perf_counter() - started) * 1000
        self.monitor.record_interaction(prompt, response.generations[0][0].text, latency_ms, node)


monitor = LLMInteractionMonitor()
monitor_callback = MonitorCallback(monitor)


# ---------------------------------------------------------------------------
# 3. 도구 정의
# ---------------------------------------------------------------------------
def get_weather(city: str) -> dict:
    """도시의 현재 날씨를 돌려준다."""
    condition, temperature = FAKE_WEATHER.get(city, ("알 수 없음", None))
    return {"city": city, "condition": condition, "temperature": temperature}


def get_exchange_rate(currency: str) -> dict:
    """통화 1 단위의 원화 환율을 돌려준다."""
    return {"currency": currency, "krw": FAKE_EXCHANGE_RATES.get(currency)}


def search_attractions(city: str) -> dict:
    """도시의 가볼 만한 곳을 돌려준다. (가장 느린 도구)"""
    return {"city": city, "places": FAKE_ATTRACTIONS.get(city, [])}


TOOLS = {
    "get_weather": get_weather,
    "get_exchange_rate": get_exchange_rate,
    "search_attractions": search_attractions,
}


# ---------------------------------------------------------------------------
# 4. Fake 모델 정의
#    실제 서비스에서는 이 자리에 ChatOpenAI 등을 넣으면 된다. 평가자는 답변 모델과 다른 모델을 쓰는 것이 좋다.
# ---------------------------------------------------------------------------
def extract_block(text: str, name: str) -> str:
    """'[이름]' 제목 아래의 블록 내용을 꺼낸다. (다음 '[' 제목 또는 끝까지)"""
    match = re.search(rf"\[{name}\]\n(.*?)(?=\n\n\[|\Z)", text, re.S)
    return match.group(1).strip() if match else ""


def find_city(text: str) -> str | None:
    return next((city for city in FAKE_WEATHER if city in text), None)


def find_currency(text: str) -> tuple[str, str, float] | None:
    """'100달러' 같은 표현에서 (통화 코드, 통화 이름, 금액) 을 찾는다."""
    for word, code in CURRENCY_WORDS.items():
        match = re.search(rf"([\d,]+)\s*{word}", text)
        if match:
            return code, word, float(match.group(1).replace(",", ""))
    return None


class FakeTravelLLM(SimpleChatModel):
    """시스템 프롬프트에 따라 계획(plan_tools) 또는 답변(answer) 역할을 한다."""

    @property
    def _llm_type(self) -> str:
        return "fake-travel-llm"

    def _call(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> str:
        system, user = messages[0].content, messages[-1].content
        if "계획 담당" in system:
            time.sleep(FAKE_LLM_DELAY["plan_tools"])
            return self._plan(system, user)
        time.sleep(FAKE_LLM_DELAY["answer"])
        return self._answer(user)

    @staticmethod
    def _plan(system: str, question: str) -> str:
        weather_only = "날씨 질문에만" in system      # v1 프롬프트의 제약
        city, currency = find_city(question), find_currency(question)

        tool_calls = []
        if city and "날씨" in question:
            tool_calls.append({"name": "get_weather", "args": {"city": city}})
        if not weather_only:
            if currency:
                tool_calls.append({"name": "get_exchange_rate", "args": {"currency": currency[0]}})
            if city and any(word in question for word in ["가볼 만한", "관광", "명소"]):
                tool_calls.append({"name": "search_attractions", "args": {"city": city}})
        return json.dumps({"tool_calls": tool_calls}, ensure_ascii=False)

    @staticmethod
    def _answer(user: str) -> str:
        question = extract_block(user, "질문")
        results = [json.loads(line) for line in extract_block(user, "도구 결과").splitlines() if line.startswith("{")]
        by_tool = {result["tool"]: result["result"] for result in results}

        sentences = []
        if "get_weather" in by_tool:
            weather = by_tool["get_weather"]
            sentences.append(f"{weather['city']}의 현재 날씨는 {weather['condition']}, 기온 {weather['temperature']}도입니다.")
        if "search_attractions" in by_tool:
            places = by_tool["search_attractions"]
            sentences.append(f"{places['city']}에서 가볼 만한 곳은 {', '.join(places['places'])}입니다.")

        currency = find_currency(question)
        if currency:
            code, word, amount = currency
            if "get_exchange_rate" in by_tool:
                rate = by_tool["get_exchange_rate"]["krw"]
                sentences.append(f"현재 환율(1{word} = {rate:,}원) 기준으로 {amount:,.0f}{word}는 {amount * rate:,.0f}원입니다.")
            else:   # 도구 없이 기억(옛 환율)으로 답한다 → 틀린 답
                rate = STALE_EXCHANGE_RATES[code]
                sentences.append(f"제가 알기로는 1{word}에 약 {rate:,}원이라, {amount:,.0f}{word}는 약 {amount * rate:,.0f}원일 거예요.")

        if not sentences:
            if any(word in question for word in ["고마", "감사"]):
                return "천만에요! 즐거운 여행 되세요."
            return "죄송해요, 그 질문은 아직 도와드리기 어려워요."
        return " ".join(sentences)


class FakeJudgeLLM(SimpleChatModel):
    """루브릭에 따라 채점하는 평가자. 실제 LLM 평가자처럼 JSON 으로 점수와 이유를 낸다."""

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
        user = messages[-1].content
        answer = extract_block(user, "평가할 답변")
        must_include = json.loads(extract_block(user, "꼭 들어가야 할 사실"))
        aspects = json.loads(extract_block(user, "물어본 항목"))

        hits = sum(fact in answer for fact in must_include)
        hedged = any(word in answer for word in ["제가 알기로는", "일 거예요"])
        accuracy = 5 if hits == len(must_include) else (1 if hits == 0 else 3)
        if hedged:
            accuracy = min(accuracy, 2)

        covered = [name for name, clues in aspects.items() if any(clue in answer for clue in clues)]
        completeness = 1 + round(4 * len(covered) / len(aspects))
        conciseness = 5 if len(answer) <= 80 else 4

        reasons = []
        if hits < len(must_include):
            reasons.append(f"핵심 사실 {len(must_include) - hits}개 누락")
        if hedged:
            reasons.append("근거 없는 추정")
        if len(covered) < len(aspects):
            reasons.append(f"'{', '.join(set(aspects) - set(covered))}' 항목 답변 없음")
        reason = ", ".join(reasons) or "참고 답변과 일치하고 질문에 빠짐없이 답함"

        return json.dumps({"accuracy": accuracy, "completeness": completeness,
                           "conciseness": conciseness, "reason": reason}, ensure_ascii=False)


travel_llm = FakeTravelLLM()

planner_chains = {
    version: ChatPromptTemplate.from_messages([("system", prompt), ("user", "{question}")]) | travel_llm | StrOutputParser()
    for version, prompt in PLANNER_PROMPTS.items()
}

answer_chain = (
    ChatPromptTemplate.from_messages([
        ("system", ANSWER_SYSTEM_PROMPT),
        ("user", "{input}"),
    ])
    | travel_llm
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
# 5. 상태(State) 정의
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    version: str                # 사용할 계획 프롬프트 버전 (v1 / v2)
    question: str               # 사용자 질문
    tool_calls: list[dict]      # A1 이 계획한 도구 호출
    tool_results: list[dict]    # A2 의 도구 실행 결과
    trajectory: list[str]       # 실제로 호출한 도구 이름 순서 (궤적 평가 대상)
    answer: str                 # 최종 답변


# ---------------------------------------------------------------------------
# 6. 에이전트 노드 정의 (평가 · 모니터링의 대상)
# ---------------------------------------------------------------------------
def plan_tools_node(state: AgentState) -> dict:
    """[A1] 계획 LLM 이 쓸 도구와 인자를 정한다."""
    reply = planner_chains[state["version"]].invoke({"question": state["question"]})
    try:
        tool_calls = json.loads(reply)["tool_calls"]
    except (json.JSONDecodeError, KeyError):
        tool_calls = []
    print(f"    [A1] plan_tools ({state['version']}): {[call['name'] for call in tool_calls] or '도구 없음'}")
    return {"tool_calls": tool_calls}


def call_tools_node(state: AgentState) -> dict:
    """[A2] 계획한 도구를 차례로 실행하고, 도구마다 지연을 모니터에 기록한다."""
    results, trajectory = [], []
    for call in state["tool_calls"]:
        started = time.perf_counter()
        time.sleep(FAKE_TOOL_DELAY[call["name"]])
        result = TOOLS[call["name"]](**call["args"])
        monitor.record_tool_call(call["name"], (time.perf_counter() - started) * 1000)

        results.append({"tool": call["name"], "result": result})
        trajectory.append(call["name"])
    return {"tool_results": results, "trajectory": trajectory}


def answer_node(state: AgentState) -> dict:
    """[A3] 도구 결과를 근거로 답변한다."""
    tool_results = "\n".join(json.dumps(result, ensure_ascii=False) for result in state.get("tool_results", []))
    answer = answer_chain.invoke({"input": ANSWER_INPUT_TEMPLATE.format(
        question=state["question"], tool_results=tool_results or "(없음)")})
    return {"answer": answer}


def route_after_plan(state: AgentState) -> str:
    return "call_tools" if state["tool_calls"] else "answer"


# ---------------------------------------------------------------------------
# 7. 그래프 구성
#    START → plan_tools ─┬─ (도구 있음) → call_tools → answer → END
#                        └─ (도구 없음) ──────────────→ answer → END
# ---------------------------------------------------------------------------
graph_builder = StateGraph(AgentState)

graph_builder.add_node("plan_tools", plan_tools_node)
graph_builder.add_node("call_tools", call_tools_node)
graph_builder.add_node("answer", answer_node)

graph_builder.add_edge(START, "plan_tools")
graph_builder.add_conditional_edges("plan_tools", route_after_plan, ["call_tools", "answer"])
graph_builder.add_edge("call_tools", "answer")
graph_builder.add_edge("answer", END)

travel_agent = graph_builder.compile()


def run_agent(version: str, question: str) -> tuple[dict, dict]:
    """에이전트를 모니터 콜백과 함께 실행하고, (최종 상태, 이번 요청의 모니터 요약) 을 돌려준다."""
    start = len(monitor.records)
    final_state = travel_agent.invoke(
        {"version": version, "question": question, "tool_results": [], "trajectory": []},
        config={"callbacks": [monitor_callback]},
    )
    usage = monitor.summarize(start)
    if usage["latency_ms"] > LATENCY_ALERT_MS:
        print(f"    ⚠ [alert] 지연 {usage['latency_ms']:.0f}ms > 기준 {LATENCY_ALERT_MS}ms")
    return final_state, usage


# ---------------------------------------------------------------------------
# 8. 평가 지표 정의
# ---------------------------------------------------------------------------
def normalize(text: str) -> list[str]:
    """비교 전에 문장부호를 지우고 공백 단위로 나눈다."""
    return re.sub(r"[^\w\s]", " ", text).split()


def evaluate_answer(answer: str, case: dict) -> dict:
    """[E1] 정답 정확도: 세 지표를 함께 본다."""
    exact_match = answer.strip() == case["reference"].strip()
    keyword_pass = all(fact in answer for fact in case["must_include"])

    predicted, reference = normalize(answer), normalize(case["reference"])
    common = sum(min(predicted.count(token), reference.count(token)) for token in set(predicted))
    if common == 0:
        f1 = 0.0
    else:
        precision, recall = common / len(predicted), common / len(reference)
        f1 = 2 * precision * recall / (precision + recall)
    return {"exact_match": exact_match, "keyword_pass": keyword_pass, "f1": f1}


def evaluate_trajectory(actual: list[str], expected: list[str]) -> dict:
    """[E2] 궤적 평가: 순서까지 같은지(완전 일치), 불필요한 호출은 없는지(정밀도), 빠뜨린 호출은 없는지(재현율)."""
    exact = actual == expected
    hits = len(set(actual) & set(expected))
    precision = hits / len(actual) if actual else 1.0
    recall = hits / len(expected) if expected else 1.0
    return {"trajectory_exact": exact, "trajectory_precision": precision, "trajectory_recall": recall}


def evaluate_with_judge(question: str, answer: str, case: dict) -> dict:
    """[E3] LLM-as-a-Judge: 루브릭으로 1~5점 채점. 형식이 틀리면 0점 처리해 눈에 띄게 한다."""
    reply = judge_chain.invoke({"input": JUDGE_INPUT_TEMPLATE.format(
        question=question,
        reference=case["reference"],
        must_include=json.dumps(case["must_include"], ensure_ascii=False),
        aspects=json.dumps(case["aspects"], ensure_ascii=False),
        answer=answer,
    )})
    try:
        scores = json.loads(reply)
        score = (scores["accuracy"] + scores["completeness"] + scores["conciseness"]) / 3
    except (json.JSONDecodeError, KeyError, TypeError):
        return {"judge_score": 0.0, "judge_reason": f"채점 결과를 해석할 수 없음: {reply!r}"}
    return {"judge_score": score, "judge_reason": scores["reason"],
            "judge_detail": f"정확 {scores['accuracy']} · 완전 {scores['completeness']} · 간결 {scores['conciseness']}"}


# ---------------------------------------------------------------------------
# 9. 평가 실행 · 리포트
# ---------------------------------------------------------------------------
def mark(ok: bool) -> str:
    return "✓" if ok else "✗"


def pad(text: str, width: int) -> str:
    """한글은 터미널에서 두 칸을 차지하므로, 표시 너비 기준으로 오른쪽을 공백으로 채운다."""
    display = sum(2 if unicodedata.east_asian_width(char) in "WF" else 1 for char in text)
    return text + " " * max(0, width - display)


def evaluate_version(version: str) -> dict:
    """[M2] 평가 세트의 모든 케이스로 한 버전을 채점하고, 지표를 모아 돌려준다."""
    print(f"\n######## {version} 평가 ########")
    results = []

    for case in EVAL_DATASET:
        print(f"\n[{case['id']}] {case['question']}")
        final_state, usage = run_agent(version, case["question"])
        answer = final_state["answer"]

        result = {"id": case["id"], "answer": answer, **usage}
        result |= evaluate_answer(answer, case)
        result |= evaluate_trajectory(final_state["trajectory"], case["expected_trajectory"])
        result |= evaluate_with_judge(case["question"], answer, case)
        results.append(result)

        print(f"    답변: {answer}")
        print(f"    [E1] EM {mark(result['exact_match'])} · 핵심 사실 {mark(result['keyword_pass'])} · F1 {result['f1']:.2f}")
        print(f"    [E2] 궤적 {final_state['trajectory']} vs 기대 {case['expected_trajectory']} → "
              f"일치 {mark(result['trajectory_exact'])} · 정밀도 {result['trajectory_precision']:.2f} · "
              f"재현율 {result['trajectory_recall']:.2f}")
        print(f"    [E3] Judge {result['judge_score']:.1f}점 ({result.get('judge_detail', '-')}) - {result['judge_reason']}")

    count = len(results)
    return {
        "exact_match_rate": sum(r["exact_match"] for r in results) / count,
        "keyword_pass_rate": sum(r["keyword_pass"] for r in results) / count,
        "avg_f1": sum(r["f1"] for r in results) / count,
        "trajectory_exact_rate": sum(r["trajectory_exact"] for r in results) / count,
        "judge_average": sum(r["judge_score"] for r in results) / count,
        "avg_latency_ms": sum(r["latency_ms"] for r in results) / count,
        "total_tokens": sum(r["tokens"] for r in results),
    }


def check_deploy_gate(metrics: dict) -> list[str]:
    """배포 게이트: 기준을 못 넘은 지표 목록을 돌려준다. 비어 있으면 배포 가능."""
    failures = []
    for name, threshold in DEPLOY_GATE.items():
        value = metrics[name]
        passed = value <= threshold if name == "avg_latency_ms" else value >= threshold
        if not passed:
            failures.append(name)
    return failures


def print_comparison(all_metrics: dict[str, dict]) -> None:
    """[M3] 버전별 지표 비교표와 배포 게이트 판정을 출력한다."""
    print("\n" + "=" * 80)
    print("[M3] 버전 비교 · 배포 게이트")

    rows = [
        ("exact_match_rate", "완전 일치율", "{:.0%}"),
        ("keyword_pass_rate", "핵심 사실 포함률", "{:.0%}"),
        ("avg_f1", "평균 F1", "{:.2f}"),
        ("trajectory_exact_rate", "궤적 일치율", "{:.0%}"),
        ("judge_average", "Judge 평균", "{:.2f}"),
        ("avg_latency_ms", "평균 지연(ms)", "{:.0f}"),
        ("total_tokens", "총 토큰", "{:d}"),
    ]
    versions = list(all_metrics)
    print(f"    {pad('지표', 18)}" + "".join(f"{v:>10}" for v in versions) + "    기준")
    for key, label, fmt in rows:
        values = "".join(f"{fmt.format(all_metrics[v][key]):>10}" for v in versions)
        if key in DEPLOY_GATE:
            sign = "≤" if key == "avg_latency_ms" else "≥"
            gate = f"{sign} {fmt.format(DEPLOY_GATE[key])}"
        else:
            gate = "(참고)"
        print(f"    {pad(label, 18)}{values}    {gate}")

    print()
    for version, metrics in all_metrics.items():
        failures = check_deploy_gate(metrics)
        if failures:
            print(f"    {version}: ✗ 배포 불가 (기준 미달: {', '.join(failures)})")
        else:
            print(f"    {version}: ✓ 배포 가능")


def print_monitor_summary() -> None:
    """세션 전체 모니터링 요약 (원래 스케치의 마지막 출력)."""
    input_tokens, output_tokens = monitor.get_total_tokens()
    usage = monitor.summarize()
    print(f"\n[monitor] 세션 합계: LLM 호출 {usage['llm_calls']}회 · 도구 호출 {usage['tool_calls']}회 · "
          f"입력 {input_tokens} / 출력 {output_tokens} 토큰 · 총 지연 {usage['latency_ms']:.0f}ms")


# ---------------------------------------------------------------------------
# 10. 실행
# ---------------------------------------------------------------------------
def main() -> None:
    print("## Evaluation and Monitoring 여행 도우미 에이전트 평가 ##")

    if "--demo" in sys.argv:
        print(f"[M1] 평가 세트: {len(EVAL_DATASET)}개 케이스 · 비교 버전: {', '.join(PLANNER_PROMPTS)}")
        all_metrics = {version: evaluate_version(version) for version in PLANNER_PROMPTS}
        print_comparison(all_metrics)
        print_monitor_summary()
        return

    print("\n여행 도우미(v2)에게 질문하세요. 호출마다 모니터링 기록이 함께 출력됩니다. (종료: q)")
    print("예시:\n    " + "\n    ".join(case["question"] for case in EVAL_DATASET))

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

        final_state, usage = run_agent("v2", question)
        print(f"\n답변: {final_state['answer']}")
        print(f"이번 요청: LLM {usage['llm_calls']}회 · 도구 {usage['tool_calls']}회 · "
              f"{usage['tokens']} 토큰 · {usage['latency_ms']:.0f}ms")

    print_monitor_summary()
    print("에이전트를 종료합니다.")


if __name__ == "__main__":
    main()
