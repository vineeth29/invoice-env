"""
FastAPI Application for the Invoice Processing Environment.

Exposes the InvoiceEnvironment over HTTP endpoints:
- POST /reset — Reset environment
- POST /step — Execute an action
- GET /state — Get current state
- GET /health — Health check
- GET /schema — Action/Observation JSON schemas
- GET /tasks — List available tasks

Usage:
    uvicorn server.app:app --host 0.0.0.0 --port 7860
"""

import os
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    from models import InvoiceAction, InvoiceObservation, InvoiceState
except ImportError:
    from ..models import InvoiceAction, InvoiceObservation, InvoiceState

try:
    from server.env import InvoiceEnvironment
    from server.tasks import list_tasks, TASKS
except ImportError:
    from .env import InvoiceEnvironment
    from .tasks import list_tasks, TASKS


# =============================================================================
# App Setup
# =============================================================================

app = FastAPI(
    title="Invoice Processing Environment",
    description=(
        "An OpenEnv-compatible RL environment for invoice processing, "
        "validation, and fraud detection."
    ),
    version="1.0.0",
)

# CORS for web interface / remote access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global environment instance
env = InvoiceEnvironment()


# =============================================================================
# Request/Response Models
# =============================================================================

class ResetRequest(BaseModel):
    """Request body for /reset endpoint."""
    seed: Optional[int] = None
    episode_id: Optional[str] = None
    task_name: str = "basic_validation"


class StepRequest(BaseModel):
    """Request body for /step endpoint."""
    action: Dict[str, Any]


class HealthResponse(BaseModel):
    """Response for /health endpoint."""
    status: str = "healthy"
    environment: str = "invoice_env"
    version: str = "1.0.0"


class TaskInfo(BaseModel):
    """Information about a task."""
    name: str
    description: str
    difficulty: str
    max_steps: int
    allowed_actions: list


# =============================================================================
# Endpoints
# =============================================================================

@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint."""
    return HealthResponse()


@app.post("/reset")
async def reset(request: ResetRequest = ResetRequest()):
    """
    Reset the environment for a new episode.

    Args:
        request: Optional reset parameters (seed, episode_id, task_name)

    Returns:
        Initial observation
    """
    try:
        observation = env.reset(
            seed=request.seed,
            episode_id=request.episode_id,
            task_name=request.task_name,
        )
        return {
            "observation": observation.model_dump(),
            "reward": observation.reward,
            "done": observation.done,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Reset failed: {str(e)}")


@app.post("/step")
async def step(request: StepRequest):
    """
    Execute an action in the environment.

    Args:
        request: Action to execute

    Returns:
        Observation, reward, and done flag
    """
    try:
        # Parse the action
        action = InvoiceAction(**request.action)

        # Execute step
        observation = env.step(action)

        return {
            "observation": observation.model_dump(),
            "reward": observation.reward,
            "done": observation.done,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Step failed: {str(e)}")


@app.get("/state")
async def get_state():
    """
    Get the current internal environment state.

    Returns:
        Full state including ground truth (for debugging/grading)
    """
    return env.state.model_dump()


@app.get("/schema")
async def get_schema():
    """
    Get JSON schemas for Action, Observation, and State.

    Returns:
        Combined schema response
    """
    return {
        "action": InvoiceAction.model_json_schema(),
        "observation": InvoiceObservation.model_json_schema(),
        "state": InvoiceState.model_json_schema(),
    }


@app.get("/tasks")
async def get_tasks():
    """
    List all available tasks with details.

    Returns:
        List of task configurations
    """
    tasks = []
    for name in list_tasks():
        config = TASKS[name]
        tasks.append(
            TaskInfo(
                name=config.name,
                description=config.description,
                difficulty=config.difficulty,
                max_steps=config.max_steps,
                allowed_actions=sorted(config.allowed_actions),
            ).model_dump()
        )
    return {"tasks": tasks}


@app.get("/score")
async def get_score():
    """
    Get the final score for the current episode.

    Returns:
        Score breakdown from the grader
    """
    try:
        result = env.get_final_score()
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# =============================================================================
# Entry Point
# =============================================================================

def main():
    """Run the server directly."""
    import uvicorn

    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "7860"))

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
