"""
第 11 讲作业：只用 create_agent + 中间件复现主从架构

结构：
    主智能体 = create_agent(model, tools=[task], middleware=[master_prompt])
        └─ task 工具：把任务派给从智能体，只收它的最终文字
    从智能体 = create_agent(model, tools=[get_weather, calculate], middleware=[worker_prompt])

两个动态提示词（@dynamic_prompt 中间件）：
    主：master_prompt  每次模型调用前，根据对话轮数/上下文动态生成主提示词
    从：worker_prompt  每次模型调用前，根据主派来的任务动态生成从提示词

运行：
    uv run create_agent_duo.py
"""

from langchain.agents import create_agent
from langchain.agents.middleware import ModelRequest, dynamic_prompt
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_ollama import ChatOllama


# 0. 模型（本地 ollama）
llm = ChatOllama(
    model="qwen3.5:9b",
    base_url="http://127.0.0.1:11434",
    temperature=0,
    reasoning=False,
)


# 1. 从智能体的工具
@tool
def get_weather(city: str) -> str:
    """查询指定城市的当前天气。"""
    data = {
        "北京": "晴，18°C，北风 2 级",
        "上海": "多云，22°C，东风 3 级",
        "广州": "小雨，26°C，南风 2 级",
    }
    return data.get(city, f"{city}：晴，20°C")


@tool
def calculate(expression: str) -> str:
    """计算只含数字和 + - * / 括号的算术表达式。"""
    allowed = set("0123456789+-*/(). ")
    if not expression or any(ch not in allowed for ch in expression):
        return "无法计算：表达式只允许数字和 + - * / 括号"
    return str(eval(expression, {"__builtins__": {}}, {}))


# 2. 从智能体：create_agent + 第一个动态提示词
WORKER_BASE = "你是从智能体。完成交给你的这一项任务，然后用简短中文给出最终答案。你不能再派发任务。"


@dynamic_prompt
def worker_prompt(request: ModelRequest) -> str:
    """从的动态提示词：读主派来的任务（本次对话的第一条用户消息），生成从的角色提示词"""
    task_text = ""
    for message in request.state["messages"]:
        if getattr(message, "type", "") == "human":
            task_text = message.content if isinstance(message.content, str) else str(message.content)
            break

    return (
        f"{WORKER_BASE}\n\n"
        f"本次任务：{task_text}\n"
        "只做这一项任务：要查天气就调 get_weather，要算术就调 calculate，不要做别的。"
    )


worker_agent = create_agent(
    model=llm,
    tools=[get_weather, calculate],
    system_prompt=WORKER_BASE,
    middleware=[worker_prompt],
)


# 3. 主智能体的派活工具：调起从智能体，只把最终文字交回主对话
def _final_text(messages: list) -> str:
    """只取最后一条没有工具调用的 AI 回复，从的工具过程不外露"""
    for message in reversed(messages):
        if getattr(message, "tool_calls", None):
            continue
        if getattr(message, "type", "") == "ai":
            content = message.content
            return content if isinstance(content, str) else str(content)
    return "(no summary)"


@tool
def task(prompt: str) -> str:
    """把一项任务派给从智能体，返回它执行后的最终文字。prompt 必须自包含。"""
    if not prompt.strip():
        return "Error: prompt is required"

    print("\n[从智能体启动]")
    result = worker_agent.invoke(
        {"messages": [HumanMessage(content=prompt)]},
        config={"recursion_limit": 60},
    )
    for message in result["messages"]:
        for call in getattr(message, "tool_calls", None) or []:
            print(f"  [从] {call['name']}: {call['args']}")
    print("[从智能体完成]")
    return _final_text(result["messages"])


# 4. 主智能体：create_agent + 第二个动态提示词
MASTER_BASE = """你是主智能体，自己不查天气、不算数。
把用户的问题拆成一项项任务，用 task 派给从智能体。
从智能体有一份全新对话，看不到你这边的内容——prompt 必须自包含，前面已经得到的数字要写进 prompt。
拿到 task 的结果后自己汇总成最终答案。一次回复里只调用一个工具。"""


@dynamic_prompt
def master_prompt(request: ModelRequest) -> str:
    """主的动态提示词：根据对话轮数调整提示词"""
    msg_count = len(request.state["messages"])
    round_no = max(1, (msg_count + 1) // 2)

    return (
        f"{MASTER_BASE}\n\n"
        f"当前是第 {round_no} 轮对话。\n"
        "如果用户的请求需要两步以上，就分多次 task 派活；一步能做完就一次 task。"
    )


master_agent = create_agent(
    model=llm,
    tools=[task],
    system_prompt=MASTER_BASE,
    middleware=[master_prompt],
)


# 5. 入口
def run():
    question = "北京今天天气怎么样？如果气温是数字，再帮我算气温乘以 2 是多少。"
    result = master_agent.invoke({"messages": [HumanMessage(content=question)]})
    print("\n=== 最终回答 ===")
    print(result["messages"][-1].content)


if __name__ == "__main__":
    run()
