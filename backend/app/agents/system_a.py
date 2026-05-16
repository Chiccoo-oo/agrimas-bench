from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage, AnyMessage
from langchain_groq import ChatGroq
import operator
import time
from .prompts import GENERALIST_SYSTEM_PROMPT


class AgentState(TypedDict):
    messages: List[AnyMessage]
    scenario: str
    current_agent: int
    log: Annotated[List[dict], operator.add]
    metrics: Annotated[List[dict], operator.add]


def create_system_a_graph(llm: ChatGroq):

    def generalist_node(state: AgentState):
        messages = state.get("messages", [])
        scenario = state.get("scenario")
        current_agent = state.get("current_agent", 1)

        system_msg = SystemMessage(content=GENERALIST_SYSTEM_PROMPT)

        if not messages:
            prompt = f"Scenario: {scenario}\nPlease provide your analysis and part of the plan."
            messages = [HumanMessage(content=prompt)]

        t0 = time.time()
        response = llm.invoke([system_msg] + messages)
        latency = round(time.time() - t0, 3)

        # Extract token usage from Groq response metadata
        usage = {}
        if hasattr(response, "response_metadata") and response.response_metadata:
            usage = response.response_metadata.get("token_usage", {})
        elif hasattr(response, "usage_metadata") and response.usage_metadata:
            meta = response.usage_metadata
            usage = {
                "prompt_tokens": getattr(meta, "input_tokens", 0),
                "completion_tokens": getattr(meta, "output_tokens", 0),
                "total_tokens": getattr(meta, "total_tokens", 0),
            }

        log_entry = {
            "agent_name": f"Generalist {current_agent}",
            "content": response.content,
            "action": "Analyzing & Planning",
        }

        metric_entry = {
            "node": f"generalist_{current_agent}",
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
            "latency_s": latency,
        }

        messages.append(response)
        return {
            "messages": messages,
            "current_agent": current_agent + 1,
            "log": [log_entry],
            "metrics": [metric_entry],
        }

    def should_continue(state: AgentState):
        if state["current_agent"] > 3:
            return END
        return "generalist_node"

    workflow = StateGraph(AgentState)
    workflow.add_node("generalist_node", generalist_node)
    workflow.set_entry_point("generalist_node")
    workflow.add_conditional_edges("generalist_node", should_continue)
    return workflow.compile()
