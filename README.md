# AgriMAS Bench

**Multi-Agent Agriculture Evaluation Platform**

AgriMAS Bench is a research-grade evaluation platform designed to benchmark and compare different Multi-Agent System (MAS) architectures for smart agriculture decision support. It provides a real-time, WebSocket-driven simulation environment to test systems on agricultural tasks like Dynamic Irrigation, Pest Mitigation, and Yield Optimization.

This repository contains the code and research paper detailing a systematic empirical comparison between:
1. **Homogeneous MAS (System A)**: A system using 3 generic LLM agents.
2. **Role-Specialized MAS (System B)**: An advanced 7-node architecture utilizing domain-specific roles (Planner, Weather, Soil, Pest, Irrigation, Critic, Synthesizer).

## Repository Structure

- `frontend/` - Next.js 16 (Turbopack) web dashboard for real-time monitoring and benchmarking visualization.
- `backend/` - Python FastAPI backend running the LangGraph multi-agent pipelines and LLM-as-a-judge evaluators.
- `paper.tex` - The accompanying IEEE-format research paper detailing the methodology and results.
- `fig_*.png` - Generated figures and screenshots used in the research paper.

## Getting Started

### Prerequisites
- Node.js (v18+)
- Python (3.10+)
- Groq API Key (for LLM inference)

### 1. Backend Setup (FastAPI)
Navigate to the backend directory and set up your Python environment:
```bash
cd backend
python -m venv venv
source venv/Scripts/activate  # On Windows
pip install -r requirements.txt
```

Set your API key in the environment (or a `.env` file inside `backend/`):
```bash
export GROQ_API_KEY="your_api_key_here"
```

Start the FastAPI server:
```bash
uvicorn app.main:app --reload
# Server will run on http://localhost:8000
```

### 2. Frontend Setup (Next.js)
Open a new terminal, navigate to the frontend directory:
```bash
cd frontend
npm install
```

Start the Next.js development server:
```bash
npm run dev
# Dashboard will be available at http://localhost:3000
```

## Running Simulations
1. Open the dashboard at `http://localhost:3000`.
2. Select a scenario from the dropdown (e.g., "Dynamic Irrigation").
3. Click "Run Simulation".
4. The dashboard will connect via WebSockets to stream the agent logs, chain-of-thought tokens, and latency metrics in real-time.
5. Once completed, the LLM-as-a-Judge will evaluate both outputs and display a head-to-head benchmark comparison.
