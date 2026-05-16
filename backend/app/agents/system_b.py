from typing import TypedDict, Annotated, List, Dict, Any
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
import operator
import time
from .prompts import (
    PLANNER_PROMPT, WEATHER_PROMPT, SOIL_PROMPT, PEST_PROMPT,
    IRRIGATION_PROMPT, CRITIC_PROMPT, SYNTHESIZER_PROMPT
)


class RoleState(TypedDict):
    scenario: str
    subtasks: str
    weather_analysis: str
    soil_analysis: str
    pest_analysis: str
    irrigation_analysis: str
    critic_review: str
    final_plan: str
    log: Annotated[List[Dict[str, Any]], operator.add]
    metrics: Annotated[List[dict], operator.add]


def _extract_usage(response) -> dict:
    """Extract token usage from a Groq LLM response."""
    if hasattr(response, "response_metadata") and response.response_metadata:
        u = response.response_metadata.get("token_usage", {})
        if u:
            return u
    if hasattr(response, "usage_metadata") and response.usage_metadata:
        m = response.usage_metadata
        return {
            "prompt_tokens": getattr(m, "input_tokens", 0),
            "completion_tokens": getattr(m, "output_tokens", 0),
            "total_tokens": getattr(m, "total_tokens", 0),
        }
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def create_system_b_graph(llm: ChatGroq):

    def execute_node(agent_name: str, prompt: str, input_text: str, state_key: str, action: str):
        sys_msg = SystemMessage(content=prompt)
        human_msg = HumanMessage(content=input_text)
        t0 = time.time()
        response = llm.invoke([sys_msg, human_msg])
        latency = round(time.time() - t0, 3)
        usage = _extract_usage(response)
        
        return {
            state_key: response.content,
            "log": [{
                "agent_name": agent_name,
                "content": response.content,
                "action": action,
                "thought": f"Processing took {latency:.2f}s using {usage.get('total_tokens', 0)} tokens",
            }],
            "metrics": [{"node": agent_name.lower().replace(" ", "_"), "latency_s": latency, **usage}],
        }

    def planner_node(state: RoleState):
        return execute_node(
            "Task Planner", PLANNER_PROMPT,
            f"User Query/Scenario:\n{state['scenario']}\nDecompose this into tasks for Weather, Soil, Pest, and Irrigation agents.",
            "subtasks", "Decomposing query"
        )

    def weather_node(state: RoleState):
        return execute_node(
            "Weather Agent", WEATHER_PROMPT,
            f"Scenario: {state['scenario']}\nTasks: {state['subtasks']}\nProvide weather analysis.",
            "weather_analysis", "Analyzing climate data"
        )

    def soil_node(state: RoleState):
        return execute_node(
            "Soil Agent", SOIL_PROMPT,
            f"Scenario: {state['scenario']}\nTasks: {state['subtasks']}\nProvide soil condition analysis.",
            "soil_analysis", "Evaluating soil conditions"
        )

    def pest_node(state: RoleState):
        return execute_node(
            "Pest Agent", PEST_PROMPT,
            f"Scenario: {state['scenario']}\nTasks: {state['subtasks']}\nProvide disease/pest diagnosis.",
            "pest_analysis", "Diagnosing pests/diseases"
        )

    def irrigation_node(state: RoleState):
        return execute_node(
            "Irrigation Agent", IRRIGATION_PROMPT,
            f"Scenario: {state['scenario']}\nTasks: {state['subtasks']}\nProvide irrigation optimization.",
            "irrigation_analysis", "Optimizing water requirements"
        )

    def critic_node(state: RoleState):
        combined_inputs = (
            f"Weather: {state.get('weather_analysis', 'None')}\n"
            f"Soil: {state.get('soil_analysis', 'None')}\n"
            f"Pest: {state.get('pest_analysis', 'None')}\n"
            f"Irrigation: {state.get('irrigation_analysis', 'None')}\n"
        )
        return execute_node(
            "Critic Agent", CRITIC_PROMPT,
            f"Scenario: {state['scenario']}\nReview these domain analyses for contradictions/errors:\n{combined_inputs}",
            "critic_review", "Verifying consistency & detecting conflicts"
        )

    def synthesizer_node(state: RoleState):
        return execute_node(
            "Decision Synthesizer", SYNTHESIZER_PROMPT,
            f"Scenario: {state['scenario']}\nVerified Insights:\n{state.get('critic_review', '')}\nSynthesize final recommendation.",
            "final_plan", "Generating final recommendation"
        )

    def domain_experts_node(state: RoleState):
        # Run sequentially to avoid blocking the async event loop
        # (ThreadPoolExecutor blocks uvicorn's event loop causing WebSocket stalls)
        merged_result: dict = {"log": [], "metrics": []}
        for node_fn in [weather_node, soil_node, pest_node, irrigation_node]:
            res = node_fn(state)
            for k, v in res.items():
                if k in ["log", "metrics"]:
                    merged_result[k].extend(v)
                else:
                    merged_result[k] = v
        return merged_result

    workflow = StateGraph(RoleState)
    
    workflow.add_node("planner", planner_node)
    workflow.add_node("domain_experts", domain_experts_node)
    workflow.add_node("critic", critic_node)
    workflow.add_node("synthesizer", synthesizer_node)
    
    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "domain_experts")
    workflow.add_edge("domain_experts", "critic")
    workflow.add_edge("critic", "synthesizer")
    workflow.add_edge("synthesizer", END)
    
    return workflow.compile()
