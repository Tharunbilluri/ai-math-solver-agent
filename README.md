# 🧮 AI Math Solver Agent

An intelligent agent that understands natural-language math questions, **selects the correct mathematical tool, executes it, and explains the reasoning step by step**. Built with LangGraph, LangChain, FastAPI, Streamlit, and SymPy.

> Core principle: **the LLM never does arithmetic itself.** It reasons about the request, picks the right deterministic tool (SymPy/NumPy), runs it, and turns the exact result into a clear explanation.

---

## Features

| Domain | Capabilities |
| --- | --- |
| **Arithmetic** | add, subtract, multiply, divide, exponents, square roots, logarithms |
| **Algebra** | solve equations, expand, simplify, factor, substitute variables |
| **Calculus** | differentiate, integrate (definite/indefinite), limits, series |
| **Matrix** | multiply, determinant, inverse, eigenvalues, rank |
| **Statistics** | mean, median, variance, standard deviation (population/sample) |
| **Plotting** | plot polynomial & trig functions, save as PNG, display in the UI |

Plus: REST API (FastAPI), chat UI (Streamlit), typed config, logging, exception handling, unit/API/agent tests (**~90% coverage**), Docker, and GitHub Actions CI.

---

## Architecture

```
                 ┌──────────────┐      ┌──────────────┐
   User ───────► │  Streamlit   │ ───► │   FastAPI    │
                 │   app.py     │ HTTP │  api/main.py │
                 └──────────────┘      └──────┬───────┘
                                              │ MathAgent.solve()
                                       ┌──────▼───────────────────────┐
                                       │        LangGraph workflow      │
                                       │  classify → solve → explain    │
                                       └──┬──────────┬──────────┬──────┘
                                          │          │          │
                              MathSolver.classify   LLM      ExplanationService
                              (heuristic router)  bind_tools  (LLM + template
                                          │       + execute    fallback)
                                          ▼          ▼
                                   ProblemType   Tools (SymPy / NumPy / Matplotlib)
```

**Workflow (LangGraph):**

1. **Accept** the user's input.
2. **Classify** the problem type with a fast deterministic router (narrows the toolset).
3. **Select** the appropriate tool — the LLM chooses among the category's tools and extracts arguments.
4. **Execute** the tool (exact SymPy/NumPy computation).
5. **Return** the structured result to the LLM.
6. **Explain** the result step by step.
7. **Return** the final response.

**Design notes**

- **Separation of concerns / SOLID:** tools, agent, services, api, and llm are independent packages; dependencies flow one way. The LLM is injected (dependency inversion) so the agent runs and tests without a real model.
- **Tools are pure functions** returning a typed `ToolResult` — no exceptions cross the boundary, so the agent always explains gracefully.
- **Degraded mode:** with no `OPENAI_API_KEY`, the API and tools still run; the agent reports that solving requires a key. The deterministic classifier and all tools work offline.

---

## Project structure

```
ai-math-solver-agent/
├── app.py                 # Streamlit UI
├── config.py              # Typed settings (pydantic-settings)
├── requirements.txt       # Runtime deps
├── requirements-dev.txt   # + test/lint tooling
├── pyproject.toml         # pytest/coverage/ruff/mypy config
├── Dockerfile
├── docker-compose.yml
├── .github/workflows/ci.yml
├── agent/                 # math_agent, workflow (LangGraph), prompts, state
├── llm/                   # model.py (ChatOpenAI factory)
├── tools/                 # calculator, algebra, calculus, matrix, statistics, plotting
├── api/                   # main.py (FastAPI)
├── models/                # schemas.py (Pydantic)
├── services/              # solver.py, explanation.py
├── utils/                 # parser, formatter, logger
├── tests/                 # unit + api + agent tests
└── assets/                # generated plots
```

---

## Installation

Requires **Python 3.12+**.

```bash
git clone <your-repo-url> && cd ai-math-solver-agent

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt                 # or requirements.txt for runtime only

cp .env.example .env       # then edit and set OPENAI_API_KEY
```

Key environment variables (see `.env.example`):

| Variable | Default | Purpose |
| --- | --- | --- |
| `OPENAI_API_KEY` | — | Enables the LLM-backed agent |
| `LLM_MODEL` | `gpt-4.1` | Chat model name |
| `LLM_TEMPERATURE` | `0.0` | Keep low for deterministic math |
| `API_BASE_URL` | `http://localhost:8000` | Backend URL the Streamlit UI calls |
| `ASSETS_DIR` | `assets` | Where plot PNGs are written |

---

## Running

**API (FastAPI):**

```bash
uvicorn api.main:app --reload --port 8000
# Docs: http://localhost:8000/docs
```

**UI (Streamlit)** — start the API first:

```bash
streamlit run app.py
# http://localhost:8501
```

**Docker (both services):**

```bash
export OPENAI_API_KEY=sk-...
docker compose up --build
# API → http://localhost:8000    UI → http://localhost:8501
```

---

## API reference

### `GET /health`
Liveness probe.
```json
{ "status": "ok", "timestamp": "2026-07-29T12:00:00+00:00" }
```

### `GET /version`
```json
{ "name": "AI Math Solver Agent", "version": "0.1.0", "model": "gpt-4.1", "llm_configured": true }
```

### `POST /solve`
Request:
```json
{ "problem": "differentiate x**3 + 2*x" }
```
Response:
```json
{
  "problem": "differentiate x**3 + 2*x",
  "problem_type": "calculus",
  "tool": "differentiate",
  "result": "3*x**2 + 2",
  "steps": ["f(x) = x**3 + 2*x", "Differentiate 1 time(s) with respect to x", "Result: 3*x**2 + 2"],
  "explanation": "... Answer: 3*x**2 + 2",
  "latex": "3 x^{2} + 2",
  "image_path": null,
  "success": true,
  "error": null
}
```

### `POST /chat`
Request:
```json
{ "message": "solve x**2 - 5x + 6 = 0", "history": [] }
```
Response includes `reply`, `problem_type`, `tool`, `steps`, `image_path`, and the updated `history`.

### `GET /assets/{filename}`
Serves a generated plot PNG (path-traversal safe).

---

## Usage examples

```bash
curl -X POST localhost:8000/solve -H 'Content-Type: application/json' \
  -d '{"problem":"what is sqrt(16) + log(100, 10)?"}'

curl -X POST localhost:8000/solve -H 'Content-Type: application/json' \
  -d '{"problem":"determinant of [[1,2],[3,4]]"}'

curl -X POST localhost:8000/solve -H 'Content-Type: application/json' \
  -d '{"problem":"plot sin(x) from -6.28 to 6.28"}'
```

Example prompts the UI handles well:

- `Differentiate x**3 + 2x`
- `Integrate x**2 from 0 to 3`
- `Solve x**2 - 5x + 6 = 0`
- `Eigenvalues of [[2,0],[0,3]]`
- `Standard deviation of 2,4,4,4,5,5,7,9`
- `Plot x**2 - 3`

---

## Testing

```bash
pytest                    # runs unit + API + agent tests with coverage
ruff check .              # lint
```

- Unit tests for **every** tool (`tests/test_calculator.py`, `test_algebra.py`, `test_calculus.py`, `test_matrix.py`, `test_statistics.py`, `test_plotting.py`).
- Agent/workflow tests (`test_agent.py`) using a `FakeLLM` — no network or API key required.
- API tests (`test_api.py`) via FastAPI's `TestClient` with a dependency-injected fake agent.
- Coverage gate: **80%** (currently ~90%).

---

## Screenshots

Add screenshots of the Streamlit chat and a generated plot here:

```
docs/screenshot-chat.png
docs/screenshot-plot.png
```

---

## CI/CD

`.github/workflows/ci.yml` runs on every push/PR to `main`:

1. **Lint** with ruff.
2. **Test** with pytest + coverage (fails under 80%).
3. **Build** the Docker image.

---

## License

MIT — see `LICENSE` (add one before publishing).
