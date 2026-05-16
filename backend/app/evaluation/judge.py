from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from app.agents.prompts import JUDGE_PROMPT
import json
import re

def evaluate_plan(llm: ChatGroq, scenario: str, final_plan: str):
    sys_msg = SystemMessage(content=JUDGE_PROMPT)
    human_msg = HumanMessage(content=f"Scenario:\n{scenario}\n\nFinal AI Plan:\n{final_plan}\n\nEvaluate and return ONLY the JSON object.")

    response = llm.invoke([sys_msg, human_msg])

    try:
        content = response.content.strip()
        # Strip markdown fences if present
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content.strip())
        content = content.strip()

        # Find the first { ... } block if there's extra text
        match = re.search(r'\{.*\}', content, re.DOTALL)
        if match:
            content = match.group(0)

        result = json.loads(content)

        # Ensure all required fields exist with safe defaults
        return {
            "actionable_precision": int(result.get("actionable_precision", 5)),
            "reasoning_traceability": int(result.get("reasoning_traceability", 5)),
            "token_efficiency": int(result.get("token_efficiency", 5)),
            "hallucination_rate": int(result.get("hallucination_rate", 5)),
            "overall_score": int(result.get("overall_score", 5)),
            "justification": result.get("justification", "Evaluation completed.")
        }
    except Exception as e:
        print(f"Failed to parse evaluation JSON: {e}\nRaw response: {response.content[:300]}")
        return {
            "actionable_precision": 0,
            "reasoning_traceability": 0,
            "token_efficiency": 0,
            "hallucination_rate": 0,
            "overall_score": 0,
            "justification": f"Parse error: {str(e)}"
        }
