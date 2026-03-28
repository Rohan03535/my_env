from fastapi import FastAPI, Request
from pydantic import BaseModel
from typing import Optional
from models import Action, Observation, StepResponse
from state import env
from tasks import TASKS

app = FastAPI(title="Email Triage OpenEnv API")

@app.get("/")
def read_root():
    return {"status": "ok", "message": "Email Triage Environment is running."}

class ResetRequest(BaseModel):
    task_name: str = "easy"

@app.post("/reset", response_model=Observation)
async def reset_env(req: Optional[ResetRequest] = None):
    task_name = req.task_name if req else "easy"
    return env.reset(task_name)

@app.post("/step", response_model=StepResponse)
async def step_env(action: Action):
    obs, reward, done, info = env.step(action)
    return StepResponse(observation=obs, reward=reward, done=done, info=info)

@app.get("/state")
async def get_state():
    return env.get_state()

@app.get("/grader")
async def get_grader():
    score = env.grade()
    return {"score": score}

@app.get("/tasks")
async def get_tasks():
    schema = Action.model_json_schema()
    task_list = [{"name": k, "description": v.description} for k, v in TASKS.items()]
    return {"tasks": task_list, "action_schema": schema}

@app.post("/baseline")
@app.get("/baseline")
def run_baseline():
    from baseline import evaluate_all
    # evaluate_all will use fastapi.testclient.TestClient to avoid network calls blocking
    scores = evaluate_all(app)
    return {"scores": scores}

def main():
    import uvicorn
    # Important: passing the app object directly instead of a module string
    # so we don't need to hardcode the folder name 'my_env.server.app:app'
    uvicorn.run(app, host="0.0.0.0", port=8000)

if __name__ == "__main__":
    main()
