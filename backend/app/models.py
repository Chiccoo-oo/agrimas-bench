from pydantic import BaseModel
from typing import List, Optional, Dict, Any

class ScenarioRequest(BaseModel):
    scenario_id: int
    system_type: str # "system_a" or "system_b"

class EvaluationResult(BaseModel):
    actionable_precision: int
    reasoning_traceability: int
    token_efficiency: int
    hallucination_rate: int
    overall_score: float
    justification: str

class AgentMessage(BaseModel):
    agent_name: str
    content: str
    thought: Optional[str] = None
    action: Optional[str] = None
    observation: Optional[str] = None
