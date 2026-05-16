import os
import json
import asyncio
import time
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from .agents.system_a import create_system_a_graph
from .agents.system_b import create_system_b_graph
from .evaluation.judge import evaluate_plan

load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

llm = ChatGroq(api_key=os.getenv("GROQ_API_KEY"), model="llama-3.1-8b-instant")
system_a_graph = create_system_a_graph(llm)
system_b_graph = create_system_b_graph(llm)

dataset_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dataset.json")
with open(dataset_path, "r") as f:
    scenarios = json.load(f)


def _sum_metrics(metric_list: list) -> dict:
    """Aggregate a list of per-node metric dicts into a single summary."""
    return {
        "llm_calls": len(metric_list),
        "total_tokens": sum(m.get("total_tokens", 0) for m in metric_list),
        "prompt_tokens": sum(m.get("prompt_tokens", 0) for m in metric_list),
        "completion_tokens": sum(m.get("completion_tokens", 0) for m in metric_list),
        "total_latency_s": round(sum(m.get("latency_s", 0) for m in metric_list), 2),
    }


async def _run_system(system_type: str, prompt: str, websocket: WebSocket) -> dict:
    """Run one system, stream logs, and return {final_plan, agent_metrics}."""
    all_metrics = []
    final_plan = ""
    last_output = {}

    if system_type == "system_a":
        state = {"messages": [], "scenario": prompt, "current_agent": 1, "log": [], "metrics": []}
        for output in system_a_graph.stream(state):
            last_output = output
            for key, value in output.items():
                if "log" in value and value["log"]:
                    await websocket.send_json({"type": "log", "data": value["log"][-1]})
                    await asyncio.sleep(0.2)
                if "metrics" in value and value["metrics"]:
                    all_metrics.extend(value["metrics"])

        # Extract final plan
        last_node = list(last_output.values())[-1] if last_output else {}
        messages = last_node.get("messages", [])
        if messages:
            msg = messages[-1]
            final_plan = msg.content if hasattr(msg, "content") else str(msg)

    elif system_type == "system_b":
        state = {"scenario": prompt, "subtasks": "", "weather_analysis": "", "soil_analysis": "", "pest_analysis": "", "irrigation_analysis": "", "critic_review": "", "final_plan": "", "log": [], "metrics": []}
        for output in system_b_graph.stream(state):
            last_output = output
            for node_name, node_state in output.items():
                # Stream each log entry individually for smooth UI updates
                if "log" in node_state and node_state["log"]:
                    for log_entry in node_state["log"]:
                        await websocket.send_json({"type": "log", "data": log_entry})
                        await asyncio.sleep(0.25)
                if "metrics" in node_state and node_state["metrics"]:
                    all_metrics.extend(node_state["metrics"])

        # Extract final_plan: check synthesizer node first, then fallback to any node with final_plan
        synthesizer_out = last_output.get("synthesizer", {})
        final_plan = synthesizer_out.get("final_plan", "")
        if not final_plan:
            for node_state in last_output.values():
                if isinstance(node_state, dict) and node_state.get("final_plan"):
                    final_plan = node_state["final_plan"]
                    break


    return {"final_plan": final_plan, "agent_metrics": _sum_metrics(all_metrics)}


@app.get("/scenarios")
def get_scenarios():
    return scenarios


@app.websocket("/ws/simulate")
async def websocket_simulate(websocket: WebSocket):
    """Single-scenario simulation with metrics."""
    await websocket.accept()
    system_type = "unknown"
    try:
        while True:
            data = await websocket.receive_text()
            request = json.loads(data)
            scenario_id = request.get("scenario_id")
            system_type = request.get("system_type")

            scenario = next((s for s in scenarios if s["id"] == int(scenario_id)), None)
            if not scenario:
                await websocket.send_json({"error": "Scenario not found"})
                continue

            # Run system
            run_result = await _run_system(system_type, scenario["prompt"], websocket)
            final_plan = run_result["final_plan"]
            agent_metrics = run_result["agent_metrics"]

            # Judge evaluation
            await websocket.send_json({
                "type": "log",
                "data": {"agent_name": "Judge", "action": "Evaluating", "content": "Running LLM-as-a-judge evaluation…"}
            })

            t0 = time.time()
            evaluation = evaluate_plan(llm, scenario["prompt"], final_plan) if final_plan else {
                "actionable_precision": 0, "reasoning_traceability": 0,
                "token_efficiency": 0, "hallucination_rate": 0,
                "overall_score": 0, "justification": "No plan to evaluate."
            }
            judge_latency = round(time.time() - t0, 2)

            # Add judge to metrics
            agent_metrics["llm_calls"] += 1
            agent_metrics["total_latency_s"] = round(agent_metrics["total_latency_s"] + judge_latency, 2)

            await websocket.send_json({
                "type": "result",
                "data": {
                    "final_plan": final_plan,
                    "evaluation": evaluation,
                    "metrics": agent_metrics,
                }
            })

    except WebSocketDisconnect:
        print(f"Client disconnected ({system_type})")
    except Exception as e:
        print(f"WebSocket error: {e}")
        try:
            await websocket.send_json({"type": "error", "data": str(e)})
        except Exception:
            pass


@app.websocket("/ws/benchmark-all")
async def websocket_benchmark_all(websocket: WebSocket):
    """
    Run ALL scenarios for BOTH systems sequentially.
    Streams progress and returns aggregated results.
    """
    await websocket.accept()
    try:
        # Wait for start signal
        await websocket.receive_text()

        all_results = []
        total = len(scenarios)

        for idx, scenario in enumerate(scenarios):
            prompt = scenario["prompt"]
            scenario_result = {
                "id": scenario["id"],
                "category": scenario["category"],
                "prompt": prompt,
            }

            for system_type in ["system_a", "system_b"]:
                await websocket.send_json({
                    "type": "progress",
                    "data": {
                        "scenario_idx": idx,
                        "total": total,
                        "scenario_id": scenario["id"],
                        "category": scenario["category"],
                        "system": system_type,
                        "message": f"[{idx + 1}/{total}] Running {system_type} on: {scenario['category']} #{scenario['id']}"
                    }
                })

                try:
                    run_result = await _run_system(system_type, prompt, websocket)
                    final_plan = run_result["final_plan"]
                    agent_metrics = run_result["agent_metrics"]

                    # Add a small delay between LLM calls to avoid rate limiting
                    await asyncio.sleep(2)

                    evaluation = evaluate_plan(llm, prompt, final_plan) if final_plan else {
                        "actionable_precision": 0, "reasoning_traceability": 0,
                        "token_efficiency": 0, "hallucination_rate": 0,
                        "overall_score": 0, "justification": "No plan generated."
                    }

                    await asyncio.sleep(2)

                    scenario_result[system_type] = {
                        "evaluation": evaluation,
                        "metrics": agent_metrics,
                    }
                except Exception as e:
                    print(f"Error on {system_type} scenario {scenario['id']}: {e}")
                    scenario_result[system_type] = {
                        "evaluation": {"actionable_precision": 0, "reasoning_traceability": 0,
                                       "token_efficiency": 0, "hallucination_rate": 0,
                                       "overall_score": 0, "justification": f"Error: {str(e)}"},
                        "metrics": {"llm_calls": 0, "total_tokens": 0, "total_latency_s": 0},
                    }

            all_results.append(scenario_result)

            # Stream partial results after each scenario
            await websocket.send_json({
                "type": "scenario_done",
                "data": scenario_result
            })

        # Send final aggregated summary
        await websocket.send_json({
            "type": "benchmark_complete",
            "data": all_results
        })

    except WebSocketDisconnect:
        print("Benchmark client disconnected")
    except Exception as e:
        print(f"Benchmark error: {e}")
        try:
            await websocket.send_json({"type": "error", "data": str(e)})
        except Exception:
            pass
