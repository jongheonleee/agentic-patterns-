"""
20. Prioritization 패턴

에이전트에게 할 일이 여러 개 쌓이면 "무엇을 먼저 할지"를 정해야 한다.
들어온 순서대로 처리하면, 서비스 장애 같은 급한 일이 문구 검토 같은 사소한 일 뒤에서 기다리게 된다.
이 패턴은 기준을 세워 작업마다 우선순위를 매기고, 그 순서대로 처리하며, 상황이 바뀌면 순서를 다시 정하는 패턴이다.

    기준 정의 (Criteria)        : 긴급도(Urgency) · 영향도(Impact) · 작업량(Effort) · 의존성(Dependency) 처럼
                                  "무엇을 보고 판단할지"를 먼저 정한다. (아이젠하워 매트릭스의 긴급 × 중요와 같은 생각)
    평가 · 점수화 (Scoring)     : LLM 은 요청 문장에서 기준값을 읽어 내고, 점수 계산과 P0 / P1 / P2 등급은 코드가 한다.
                                  같은 입력에 늘 같은 등급이 나오고, 왜 그 등급인지 설명할 수 있다.
    배정 (Resource Allocation)  : 작업에 필요한 기술을 가진 담당자 중, 지금 일이 가장 적은 사람에게 맡긴다.
    정렬 · 스케줄링 (Ordering)  : 등급 → 점수 → 등록 순서로 작업 큐를 정렬한다. 선행 작업이 안 끝난 작업은 뒤로 미룬다.
    동적 재우선순위 (Re-prioritization) : 긴급한 일이 새로 들어오거나 선행 작업이 끝나면 큐의 순서가 바로 바뀐다.

이 예제는 "요청을 받아 작업을 만들고, 우선순위를 매기고, 담당자를 배정하는 PM(프로젝트 매니저) 에이전트"다.

흐름:
    M1. 사용자 요청 입력 (예: 결제 페이지가 전부 500 에러야! 지금 당장 고쳐야 해.)
      → [PM 에이전트 그래프 (ReAct)] P1. agent : 생각 → 다음에 부를 도구 결정 (tool_calls)
                                       ├─ 도구 호출 있음 → P2. tools : 도구 실행 → 결과(ToolMessage) → 다시 P1
                                       └─ 도구 호출 없음 → 최종 답변
          도구 목록
            create_task           : 작업 생성 (필요 기술 · 선행 작업)
            assess_priority       : 긴급도 · 영향도 · 작업량 → 점수 → P0 / P1 / P2 (코드가 계산)
            assign_task_to_worker : 담당자 배정. 이름이 없으면 기술이 맞고 일이 가장 적은 사람에게 자동 배정
            complete_task         : 작업 완료 처리 → 이 작업을 기다리던 작업이 풀린다
            list_all_tasks        : 우선순위 순으로 정렬된 작업 큐 조회
      → M2. 에이전트 답변 + 정렬된 작업 큐 출력 (맨 앞 작업이 바뀌면 "재우선순위"로 표시)

왜 쓰는가:
    - 일이 많을수록 순서가 결과를 좌우한다. 급하고 중요한 일을 먼저 하면 같은 자원으로 더 큰 문제를 막는다.
    - 기준과 점수 공식이 코드에 있으면, 등급이 그때그때 달라지지 않고 "왜 P0 인가"를 설명할 수 있다.
    - 의존성과 담당자 부하까지 보면, 시작할 수 없는 일이나 한 사람에게 몰린 일을 피할 수 있다.
    - 상황은 계속 바뀐다. 새 요청 · 완료 소식이 들어올 때마다 큐를 다시 정렬해야 한다.

다른 패턴과의 차이:
    - 02. Routing 은 요청을 "누가 처리할지" 고른다. 여기서는 처리할 일들 사이에서 "무엇을 먼저 할지"를 고른다.
    - 06. Planning 은 목표를 단계로 나눈다. 우선순위는 나뉜 단계 · 작업들의 실행 순서를 정한다.
    - 16. Resource-Aware Optimization 이 "얼마나 싼 수단으로"를 고른다면, 여기서는 "어떤 일에 먼저 자원을 쓸지"를 고른다.

원래 스케치와의 대응:
    - 원래 스케치는 ChatOpenAI(gpt-4o-mini) + create_react_agent + AgentExecutor 로 PM 에이전트를 만들고,
      SuperSimpleTaskManager(작업 저장소)와 create_new_task / assign_priority_to_task / list_all_tasks 도구를 쓰는 구조였다.
    - 여기서는 API 키 · 네트워크 없이 실행되도록 다음과 같이 바꿨다.
        에이전트   : create_react_agent + AgentExecutor → LangGraph 의 agent ↔ tools 루프 (ToolNode · tools_condition)
        LLM        : ChatOpenAI                         → 대화 기록을 읽고 다음 도구를 고르는 규칙 기반 Fake 모델
        우선순위   : LLM 이 P0~P2 를 직접 정함          → LLM 은 기준값만 읽고, 등급은 assess_priority 가 공식으로 계산
    - 작업 저장소(SuperSimpleTaskManager)와 Task 모델, model_copy 로 안전하게 갱신하는 방식은 그대로 살리고,
      기준값 · 점수 · 의존성 · 상태 필드와 우선순위 정렬(작업 큐), 담당자 자동 배정, 완료 처리를 추가했다.
    - 원래 스케치의 버그도 함께 고쳤다.
        · 오타: Optianl → Optional, chatOpenAI → ChatOpenAI, ConverssationBufferMemory, task.prioirity, prioirty,
                task__manager, assign_prioirty_to_task(_tool)
        · update_task(task_id, prioirty) 처럼 위치 인자로 넘겨 **kwargs 에 들어가지 않던 문제 → priority=... 로 전달
        · worker.name (정의되지 않은 변수) → worker_name
        · 우선순위 도구에 담당자용 스키마(AssignWorkerArgs)를 붙였던 문제, CreateTaskArgs 에 있지만 쓰이지 않던 priority 필드
        · 담당자 배정 도구가 pm_tools 에 빠져 있어 에이전트가 배정을 할 수 없던 문제
        · list_all_tasks 의 문자열 사이에 쉼표 · 공백이 없어 필드가 붙어 출력되던 문제
        · 정의되지 않은 run_simulation 을 asyncio.run 으로 실행하던 문제
    - 실제 서비스에서는 Fake 모델 자리에 ChatOpenAI(model="gpt-4o-mini").bind_tools(pm_tools) 를 넣으면 된다.

학습용이므로 실제 API 대신 Fake 모델을 사용한다.
아래 예시 요청을 차례로 입력하면 우선순위가 매겨지고 큐가 바뀌는 과정을 직접 확인할 수 있다.
    1) 마케팅 웹사이트 문구 검토 작업 만들어줘. 급하지 않으니 리뷰팀에게 맡겨.
                                         → 긴급 1 · 영향 1 → P2 → 리뷰팀
    2) 새 로그인 시스템 구현 작업 만들어줘. 다음 주 출시에 필요하고 사용자 전체가 영향받아. 지아에게 맡겨.
                                         → 긴급 2 · 영향 3 → P1 → 큐 맨 앞이 바뀜 (재우선순위)
    3) 로그인 시스템 QA 테스트 작업도 만들어줘. 로그인 구현이 끝나야 할 수 있어.
                                         → 목록 조회로 선행 작업 찾기 → P1 이지만 "대기"(선행 미완료) → 담당 자동 배정
    4) 결제 페이지가 전부 500 에러야! 지금 당장 고쳐야 해. 담당은 알아서 정해줘.
                                         → 긴급 3 · 영향 3 → P0 → 일이 적은 백엔드 담당 자동 배정 → 큐 맨 앞
    5) 로그인 시스템 구현 끝났어. 완료 처리해줘.
                                         → 목록에서 작업 찾기 → 완료 → QA 작업의 대기가 풀림
    6) 지금 작업 목록 보여줘                → 우선순위 순 작업 큐
`python 20-prioritization.py --demo` 로 실행하면 위 예시를 차례로 자동 실행한다.
"""
import re
import sys
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import tool
from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# 1. 설정 · 상수
# ---------------------------------------------------------------------------
# 점수 공식: 긴급도와 영향도는 높을수록, 작업량은 적을수록 먼저 한다. (각 기준은 1~3)
URGENCY_WEIGHT = 3
IMPACT_WEIGHT = 2
EFFORT_WEIGHT = 1

# 점수 → 등급 기준 (점수 범위: 3×1 + 2×1 - 3 = 2 ~ 3×3 + 2×3 - 1 = 14)
PRIORITY_THRESHOLDS = [("P0", 12), ("P1", 8), ("P2", 0)]
PRIORITY_ORDER = {"P0": 0, "P1": 1, "P2": 2, None: 3}

# 담당자와 보유 기술. 자동 배정은 기술이 맞는 사람 중 진행 중인 작업이 가장 적은 사람을 고른다.
WORKERS = {
    "민수": ["backend"],
    "지아": ["frontend", "backend"],
    "리뷰팀": ["review", "qa"],
}

PM_SYSTEM_PROMPT = """당신은 프로젝트 매니저(PM) 에이전트입니다. 요청을 작업으로 만들고 우선순위를 정해 담당자에게 배정합니다.
작업 순서:
1. 다른 작업이 끝나야 할 수 있는 일이면 먼저 list_all_tasks 로 선행 작업의 ID 를 찾으세요.
2. create_task 로 작업을 만드세요.
3. 요청에서 긴급도 · 영향도 · 작업량(각 1~3)을 읽어 assess_priority 를 호출하세요. 등급은 도구가 정합니다.
4. assign_task_to_worker 로 담당자를 배정하세요. 요청에 담당자가 없으면 worker_name 을 비워 자동 배정하세요.
완료 소식이면 list_all_tasks 로 작업을 찾아 complete_task 를 호출하세요. 모든 도구 호출이 끝나면 결과를 짧게 보고하세요."""

# Fake 모델이 요청 문장에서 기준값을 읽어 낼 때 쓰는 단서 (실제 LLM 은 문맥으로 판단한다)
URGENCY_CUES = [(3, ["지금 당장", "장애", "긴급", "!"]), (1, ["급하지 않", "천천히", "여유"]), (2, ["다음 주", "이번 주", "출시"])]
IMPACT_CUES = [(3, ["전부", "전체", "모든 사용자", "매출"]), (1, ["마케팅", "문구", "내부"])]
DEPENDENCY_CUES = ["끝나야", "이후에", "다음에 해야"]

# Fake 모델이 알아보는 작업 종류. 앞에 있는 항목이 먼저 매칭된다. (QA 를 로그인 구현보다 먼저 둔다)
FAKE_TASK_CATALOG = [
    {"keywords": ["마케팅"], "description": "마케팅 웹사이트 문구 검토", "skill": "review", "effort": 1},
    {"keywords": ["QA"], "description": "로그인 시스템 QA 테스트", "skill": "qa", "effort": 2,
     "depends_on_keyword": "로그인 시스템 구현"},
    {"keywords": ["로그인", "구현"], "description": "새 로그인 시스템 구현", "skill": "backend", "effort": 3},
    {"keywords": ["결제"], "description": "결제 페이지 500 에러 긴급 수정", "skill": "backend", "effort": 2},
]

DEMO_REQUESTS = [
    "마케팅 웹사이트 문구 검토 작업 만들어줘. 급하지 않으니 리뷰팀에게 맡겨.",
    "새 로그인 시스템 구현 작업 만들어줘. 다음 주 출시에 필요하고 사용자 전체가 영향받아. 지아에게 맡겨.",
    "로그인 시스템 QA 테스트 작업도 만들어줘. 로그인 구현이 끝나야 할 수 있어.",
    "결제 페이지가 전부 500 에러야! 지금 당장 고쳐야 해. 담당은 알아서 정해줘.",
    "로그인 시스템 구현 끝났어. 완료 처리해줘.",
    "지금 작업 목록 보여줘",
]


# ---------------------------------------------------------------------------
# 2. 작업 모델 · 작업 저장소 (원래 스케치의 Task · SuperSimpleTaskManager 를 완성)
# ---------------------------------------------------------------------------
class Task(BaseModel):
    id: str
    description: str
    skill: str = "general"                      # 필요한 기술 (담당자 자동 배정에 사용)
    depends_on: str | None = None               # 선행 작업 ID. 그 작업이 끝나야 시작할 수 있다
    urgency: int | None = None                  # 긴급도 1~3
    impact: int | None = None                   # 영향도 1~3
    effort: int | None = None                   # 작업량 1~3
    score: int | None = None                    # 우선순위 점수
    priority: str | None = None                 # P0 / P1 / P2
    assigned_to: str | None = None
    status: Literal["open", "done"] = "open"


class SuperSimpleTaskManager:
    def __init__(self):
        self.tasks: dict[str, Task] = {}
        self.next_task_id = 1

    def create_task(self, description: str, skill: str = "general", depends_on: str | None = None) -> Task:
        task_id = f"TASK-{self.next_task_id:03d}"
        self.tasks[task_id] = Task(id=task_id, description=description, skill=skill, depends_on=depends_on)
        self.next_task_id += 1
        return self.tasks[task_id]

    def update_task(self, task_id: str, **kwargs: Any) -> Task | None:
        """Pydantic 의 model_copy 로 작업을 안전하게 갱신한다. (원본을 직접 고치지 않고 새 객체로 바꾼다)"""
        task = self.tasks.get(task_id)
        if task is None:
            return None

        update_data = {key: value for key, value in kwargs.items() if value is not None}
        self.tasks[task_id] = task.model_copy(update=update_data)
        return self.tasks[task_id]

    def is_blocked(self, task: Task) -> bool:
        """선행 작업이 아직 끝나지 않았으면 시작할 수 없다."""
        if task.depends_on is None:
            return False
        dependency = self.tasks.get(task.depends_on)
        return dependency is not None and dependency.status != "done"

    def worker_load(self, worker_name: str) -> int:
        return sum(task.assigned_to == worker_name and task.status == "open" for task in self.tasks.values())

    def queue(self) -> list[Task]:
        """진행 중인 작업을 처리할 순서로 정렬한다.
        정렬 키: 시작 가능 여부(대기 작업은 뒤로) → 등급 → 점수(높은 순) → 등록 순서
        """
        open_tasks = [task for task in self.tasks.values() if task.status == "open"]
        return sorted(open_tasks, key=lambda task: (
            self.is_blocked(task),
            PRIORITY_ORDER[task.priority],
            -(task.score or 0),
            task.id,
        ))

    def list_all_tasks(self) -> str:
        if not self.tasks:
            return "등록된 작업이 없습니다."

        lines = ["[작업 큐 - 처리 순서]"]
        for rank, task in enumerate(self.queue(), 1):
            state = f"대기 ({task.depends_on} 완료 필요)" if self.is_blocked(task) else "시작 가능"
            lines.append(
                f"{rank}. [{task.priority or '미정'}] {task.id} {task.description} | "
                f"담당: {task.assigned_to or '미배정'} | 점수: {task.score if task.score is not None else '-'} | 상태: {state}"
            )

        done = [task for task in self.tasks.values() if task.status == "done"]
        if done:
            lines.append("[완료]")
            lines += [f"   ✓ {task.id} {task.description} ({task.assigned_to or '미배정'})" for task in done]
        return "\n".join(lines)


task_manager = SuperSimpleTaskManager()


# ---------------------------------------------------------------------------
# 3. 우선순위 계산 (기준 → 점수 → 등급)
#    LLM 이 등급을 직접 정하게 하면 같은 요청에도 등급이 흔들린다. 공식은 코드에 두고, LLM 은 기준값만 읽는다.
# ---------------------------------------------------------------------------
def calculate_priority(urgency: int, impact: int, effort: int) -> tuple[int, str]:
    score = URGENCY_WEIGHT * urgency + IMPACT_WEIGHT * impact - EFFORT_WEIGHT * effort
    priority = next(level for level, threshold in PRIORITY_THRESHOLDS if score >= threshold)
    return score, priority


def pick_worker(skill: str) -> str | None:
    """기술이 맞는 담당자 중 진행 중인 작업이 가장 적은 사람을 고른다. (동률이면 먼저 등록된 사람)"""
    candidates = [name for name, skills in WORKERS.items() if skill in skills or skill == "general"]
    if not candidates:
        return None
    return min(candidates, key=task_manager.worker_load)


# ---------------------------------------------------------------------------
# 4. 도구 정의
#    args_schema 의 Field 설명은 LLM 에게 그대로 전달되어 "어떤 값을 넣어야 하는지" 알려 준다.
# ---------------------------------------------------------------------------
class CreateTaskArgs(BaseModel):
    description: str = Field(description="작업에 대한 상세 설명")
    skill: str = Field(description="필요한 기술: backend, frontend, review, qa, general 중 하나")
    depends_on: str = Field(default="", description="먼저 끝나야 하는 선행 작업의 ID. 없으면 빈 문자열")


class AssessPriorityArgs(BaseModel):
    task_id: str = Field(description="우선순위를 매길 작업의 ID. 예: 'TASK-001'")
    urgency: int = Field(ge=1, le=3, description="긴급도. 1=급하지 않음, 2=기한 있음, 3=지금 당장")
    impact: int = Field(ge=1, le=3, description="영향도. 1=일부 · 내부, 2=보통, 3=사용자 전체 · 매출")
    effort: int = Field(ge=1, le=3, description="작업량. 1=작음, 2=보통, 3=큼")


class AssignWorkerArgs(BaseModel):
    task_id: str = Field(description="배정할 작업의 ID. 예: 'TASK-001'")
    worker_name: str = Field(default="", description="담당자 이름. 비워 두면 기술과 부하를 보고 자동 배정")


class CompleteTaskArgs(BaseModel):
    task_id: str = Field(description="완료할 작업의 ID. 예: 'TASK-001'")


@tool(args_schema=CreateTaskArgs)
def create_task(description: str, skill: str, depends_on: str = "") -> str:
    """새 작업을 생성하고 ID 를 받는다. 다른 작업 도구보다 먼저 호출해야 한다."""
    if depends_on and depends_on not in task_manager.tasks:
        return f"선행 작업 {depends_on} 을(를) 찾을 수 없습니다."
    task = task_manager.create_task(description, skill, depends_on or None)
    suffix = f" (선행 작업: {depends_on})" if depends_on else ""
    return f"작업 {task.id} 생성: '{task.description}'{suffix}"


@tool(args_schema=AssessPriorityArgs)
def assess_priority(task_id: str, urgency: int, impact: int, effort: int) -> str:
    """긴급도 · 영향도 · 작업량으로 점수를 계산해 P0 / P1 / P2 등급을 매긴다."""
    score, priority = calculate_priority(urgency, impact, effort)
    task = task_manager.update_task(task_id, urgency=urgency, impact=impact, effort=effort,
                                    score=score, priority=priority)
    if task is None:
        return f"작업 {task_id} 을(를) 찾을 수 없습니다."
    return (f"{task_id} 우선순위 {priority} (점수 {score} = 긴급 {urgency}×{URGENCY_WEIGHT} "
            f"+ 영향 {impact}×{IMPACT_WEIGHT} - 작업량 {effort}×{EFFORT_WEIGHT})")


@tool(args_schema=AssignWorkerArgs)
def assign_task_to_worker(task_id: str, worker_name: str = "") -> str:
    """작업을 담당자에게 배정한다. 이름이 없으면 기술이 맞고 진행 중인 작업이 가장 적은 사람에게 배정한다."""
    task = task_manager.tasks.get(task_id)
    if task is None:
        return f"작업 {task_id} 을(를) 찾을 수 없습니다."

    how = "지정"
    if not worker_name:
        worker_name = pick_worker(task.skill)
        if worker_name is None:
            return f"'{task.skill}' 기술을 가진 담당자가 없습니다."
        how = f"자동 - {task.skill} 담당 중 진행 작업 {task_manager.worker_load(worker_name)}개로 가장 적음"
    elif worker_name not in WORKERS:
        return f"담당자 '{worker_name}' 을(를) 찾을 수 없습니다. 가능한 담당자: {', '.join(WORKERS)}"

    task_manager.update_task(task_id, assigned_to=worker_name)
    return f"{task_id} 담당자: {worker_name} ({how})"


@tool(args_schema=CompleteTaskArgs)
def complete_task(task_id: str) -> str:
    """작업을 완료 처리한다. 이 작업을 기다리던 작업은 시작할 수 있게 된다."""
    task = task_manager.update_task(task_id, status="done")
    if task is None:
        return f"작업 {task_id} 을(를) 찾을 수 없습니다."

    unblocked = [other.id for other in task_manager.tasks.values()
                 if other.depends_on == task_id and other.status == "open"]
    suffix = f" → 대기가 풀린 작업: {', '.join(unblocked)}" if unblocked else ""
    return f"{task_id} '{task.description}' 완료{suffix}"


@tool
def list_all_tasks() -> str:
    """현재 등록된 모든 작업을 우선순위 순(처리 순서)으로 조회한다."""
    return task_manager.list_all_tasks()


pm_tools = [create_task, assess_priority, assign_task_to_worker, complete_task, list_all_tasks]


# ---------------------------------------------------------------------------
# 5. Fake 모델 정의
#    실제 LLM 처럼 대화 기록(요청 + 지금까지의 도구 결과)을 읽고, 다음에 부를 도구를 tool_calls 로 돌려준다.
#    실제 서비스에서는 이 자리에 ChatOpenAI(model="gpt-4o-mini") 를 넣고 .bind_tools(pm_tools) 하면 된다.
# ---------------------------------------------------------------------------
def read_level(text: str, cues: list[tuple[int, list[str]]], default: int = 2) -> int:
    """요청 문장에서 단서를 찾아 1~3 단계 값을 읽는다. 단서가 없으면 보통(2)."""
    for level, words in cues:
        if any(word in text for word in words):
            return level
    return default


def find_task_id(task_list: str, text: str) -> str | None:
    """작업 목록에서 text 와 단어가 가장 많이 겹치는 작업의 ID 를 찾는다."""
    words = [word for word in re.findall(r"\w+", text) if len(word) >= 2]
    best_id, best_hits = None, 0
    for line in task_list.splitlines():
        match = re.search(r"TASK-\d+", line)
        hits = sum(word in line for word in words)
        if match and hits > best_hits:
            best_id, best_hits = match.group(0), hits
    return best_id


class FakePMLLM(BaseChatModel):
    """ReAct 를 흉내 내는 PM 모델. 매 호출마다 '생각'과 함께 다음 도구 호출 하나를 낸다."""

    @property
    def _llm_type(self) -> str:
        return "fake-pm-llm"

    def bind_tools(self, tools: list, **kwargs: Any) -> "FakePMLLM":
        return self     # 도구 목록은 규칙에 이미 들어 있으므로 그대로 돌려준다

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        start = max(i for i, message in enumerate(messages) if isinstance(message, HumanMessage))
        request = messages[start].content
        observations = {m.name: m.content for m in messages[start + 1:] if isinstance(m, ToolMessage)}
        return ChatResult(generations=[ChatGeneration(message=self._decide(request, observations))])

    @staticmethod
    def _call(thought: str, name: str, args: dict) -> AIMessage:
        return AIMessage(content=thought, tool_calls=[{"name": name, "args": args, "id": f"call_{name}"}])

    def _decide(self, request: str, done: dict[str, str]) -> AIMessage:
        # (1) 완료 소식: 목록에서 작업을 찾아 완료 처리
        if "완료" in request:
            if "list_all_tasks" not in done:
                return self._call("어떤 작업이 끝났는지 ID 를 알아야 한다. 목록부터 본다.", "list_all_tasks", {})
            if "complete_task" not in done:
                task_id = find_task_id(done["list_all_tasks"], request)
                if task_id is None:
                    return AIMessage(content="완료할 작업을 목록에서 찾지 못했습니다. 작업 ID 를 알려 주세요.")
                return self._call(f"요청과 가장 비슷한 작업은 {task_id} 다. 완료 처리한다.", "complete_task", {"task_id": task_id})
            return AIMessage(content=done["complete_task"])

        # (2) 목록 조회
        if any(word in request for word in ["목록", "보여줘", "현황"]):
            if "list_all_tasks" not in done:
                return self._call("현재 작업 큐를 조회한다.", "list_all_tasks", {})
            return AIMessage(content="현재 작업 큐를 조회했습니다. 맨 위 작업부터 처리하면 됩니다.")

        # (3) 새 작업: (선행 작업 찾기) → 생성 → 우선순위 → 배정
        entry = next((item for item in FAKE_TASK_CATALOG
                      if all(keyword in request for keyword in item["keywords"])), None)
        description = entry["description"] if entry else re.sub(r"(작업\s*)?(만들어)?(해)?줘[.!?\s]*$", "", request).strip()
        needs_dependency = entry is not None and "depends_on_keyword" in entry \
            and any(cue in request for cue in DEPENDENCY_CUES)

        if needs_dependency and "list_all_tasks" not in done:
            return self._call("다른 작업이 끝나야 할 수 있는 일이다. 선행 작업의 ID 를 목록에서 찾는다.", "list_all_tasks", {})

        if "create_task" not in done:
            depends_on = ""
            if needs_dependency:
                depends_on = find_task_id(done["list_all_tasks"], entry["depends_on_keyword"]) or ""
            args = {"description": description, "skill": entry["skill"] if entry else "general", "depends_on": depends_on}
            return self._call("요청을 작업으로 등록한다.", "create_task", args)

        task_id = re.search(r"TASK-\d+", done["create_task"]).group(0)

        if "assess_priority" not in done:
            urgency = read_level(request, URGENCY_CUES)
            impact = read_level(request, IMPACT_CUES)
            effort = entry["effort"] if entry else 2
            thought = f"요청에서 읽은 기준: 긴급도 {urgency}, 영향도 {impact}, 작업량 {effort}. 등급은 도구에 맡긴다."
            return self._call(thought, "assess_priority",
                              {"task_id": task_id, "urgency": urgency, "impact": impact, "effort": effort})

        if "assign_task_to_worker" not in done:
            worker = next((name for name in WORKERS if f"{name}에게" in request), "")
            thought = f"요청에서 담당자({worker})를 지정했다." if worker else "담당자 지정이 없다. 자동 배정에 맡긴다."
            return self._call(thought, "assign_task_to_worker", {"task_id": task_id, "worker_name": worker})

        priority = re.search(r"우선순위 (P\d)", done["assess_priority"]).group(1)
        worker = re.search(r"담당자: (\S+)", done["assign_task_to_worker"]).group(1)
        return AIMessage(content=f"'{description}' 를 {task_id} 로 등록했습니다. 우선순위 {priority}, 담당 {worker}.")


llm_with_tools = FakePMLLM().bind_tools(pm_tools)


# ---------------------------------------------------------------------------
# 6. 노드 정의
# ---------------------------------------------------------------------------
def agent_node(state: MessagesState) -> dict:
    """[P1] 지금까지의 대화와 도구 결과를 보고 생각한 뒤, 다음 도구를 고르거나 최종 답변을 낸다."""
    response = llm_with_tools.invoke([SystemMessage(content=PM_SYSTEM_PROMPT)] + state["messages"])
    if response.tool_calls:
        call = response.tool_calls[0]
        args = ", ".join(f"{key}={value!r}" for key, value in call["args"].items())
        print(f"\n[P1] 생각: {response.content}")
        print(f"     행동: {call['name']}({args})")
    return {"messages": [response]}


tool_node = ToolNode(pm_tools)


def tools_node(state: MessagesState) -> dict:
    """[P2] 도구를 실행하고 결과(관찰)를 대화 기록에 추가한다."""
    result = tool_node.invoke(state)
    for message in result["messages"]:
        print("[P2] 관찰: " + message.content.replace("\n", "\n           "))
    return result


# ---------------------------------------------------------------------------
# 7. 그래프 구성
#    START → agent ─┬─ (tool_calls 있음) → tools → agent (반복)
#                   └─ (tool_calls 없음) → END
#    원래 스케치의 AgentExecutor 가 내부에서 돌리던 ReAct 루프를 그래프로 드러냈다.
# ---------------------------------------------------------------------------
graph_builder = StateGraph(MessagesState)

graph_builder.add_node("agent", agent_node)
graph_builder.add_node("tools", tools_node)

graph_builder.add_edge(START, "agent")
graph_builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
graph_builder.add_edge("tools", "agent")

pm_agent = graph_builder.compile()


# ---------------------------------------------------------------------------
# 8. 실행
# ---------------------------------------------------------------------------
def handle_request(request: str) -> None:
    print(f"\n[M1] 요청: {request}")
    previous_top = next(iter(task_manager.queue()), None)

    final_state = pm_agent.invoke({"messages": [HumanMessage(content=request)]}, config={"recursion_limit": 20})
    print(f"\n[M2] PM 에이전트: {final_state['messages'][-1].content}")

    queue = task_manager.queue()
    if queue and previous_top and queue[0].id != previous_top.id:
        print(f"     ↑ 재우선순위: 맨 앞 작업이 {previous_top.id} → {queue[0].id} ({queue[0].priority}) 로 바뀜")
    print("     " + task_manager.list_all_tasks().replace("\n", "\n     "))


def main() -> None:
    print("## Prioritization PM 에이전트 실행 ##")
    print(f"점수 = 긴급도×{URGENCY_WEIGHT} + 영향도×{IMPACT_WEIGHT} - 작업량×{EFFORT_WEIGHT} → "
          + " · ".join(f"{level} ≥ {threshold}" for level, threshold in PRIORITY_THRESHOLDS[:-1]) + " · 나머지 P2")
    print("담당자: " + ", ".join(f"{name}({'/'.join(skills)})" for name, skills in WORKERS.items()))

    if "--demo" in sys.argv:
        for request in DEMO_REQUESTS:
            print("\n" + "=" * 80)
            handle_request(request)
        return

    print("\nPM 에이전트에게 요청하세요. (종료: q)")
    print("예시:\n    " + "\n    ".join(DEMO_REQUESTS))

    while True:
        try:
            request = input("\n요청> ").strip()
        except (EOFError, KeyboardInterrupt):    # Ctrl+D / Ctrl+C 도 오류 없이 종료
            print()
            break

        if request.lower() in {"q", "quit", "exit"}:
            break
        if not request:
            continue
        handle_request(request)

    print("에이전트를 종료합니다.")


if __name__ == "__main__":
    main()
