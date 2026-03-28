"""
Inference Script for Email Triage Environment
===================================
MANDATORY
- Before submitting, ensure the following variables are defined in your environment configuration:
    API_BASE_URL   The API endpoint for the LLM.
    MODEL_NAME     The model identifier to use for inference.
    HF_TOKEN       Your Hugging Face / API key.

- The inference script must be named `inference.py` and placed in the root directory of the project
- Participants must use OpenAI Client for all LLM calls using above variables
"""

import os
import json
import textwrap
from typing import List, Dict, Optional

import httpx
from openai import OpenAI

# --- Required Environment Variables ---
API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")
MODEL_NAME = os.getenv("MODEL_NAME")

# --- Environment Config ---
ENV_URL = os.getenv("ENV_URL", "https://rohan3535-my-env.hf.space")
TASKS = ["easy", "medium", "hard"]
MAX_STEPS = 25
TEMPERATURE = 0.2
MAX_TOKENS = 300

SYSTEM_PROMPT = textwrap.dedent("""
You are an expert email triage agent. You process emails one at a time.

WORKFLOW FOR EACH EMAIL:
1. Read the email and the task description carefully.
2. Perform the required actions (categorize, route, and/or draft_reply).
3. ALWAYS finish by archiving the email to move to the next one.

Available actions (one per step):
- categorize: Requires "category" (e.g., "Tech Support", "Billing").
- route: Requires "department" (e.g., "Billing", "Executive", "Product", "Legal").
- draft_reply: Requires "reply_text" (write a helpful reply).
- archive: Finishes this email and moves to the next. ALWAYS do this after other actions.
- skip: Skips the email. NEVER use this — it costs -0.1 points.

CRITICAL RULES:
- After you route or categorize or draft_reply, your NEXT action MUST be "archive".
- Do NOT repeat the same action on the same email. Once routed, archive it.
- Do NOT skip. Always process and archive.
- For spam emails, just archive immediately (no need to route or reply).
- Read the task description to know exactly which actions are needed for each email.

EXAMPLES:
- Spam email → archive
- Support email (task says categorize) → categorize as "Tech Support", then archive
- Refund email (task says route to Billing and draft reply) → route to "Billing", then draft_reply, then archive

Respond with ONLY a JSON object:
{
  "action_type": "string",
  "category": "string or null",
  "department": "string or null",
  "reply_text": "string or null"
}
""").strip()


def call_env(method: str, endpoint: str, payload: dict = None) -> dict:
    """Make an HTTP request to the environment."""
    url = f"{ENV_URL}{endpoint}"
    with httpx.Client(timeout=30) as client:
        if method == "GET":
            resp = client.get(url)
        else:
            resp = client.post(url, json=payload or {})
        resp.raise_for_status()
        return resp.json()


def build_user_prompt(task_name: str, task_desc: str, observation: dict, history: List[str], step: int) -> str:
    email = observation.get("current_email")
    remaining = observation.get("remaining_emails", 0)
    message = observation.get("message", "")

    email_str = json.dumps(email, indent=2) if email else "No email (inbox empty)"
    history_str = "\n".join(history[-6:]) if history else "None"

    return textwrap.dedent(f"""
Task: {task_name}
Task Description: {task_desc}
Step: {step}
Remaining Emails: {remaining}
Last Message: {message}

Current Email:
{email_str}

Previous Actions:
{history_str}

Decide your next action. Respond with ONLY a JSON object.
    """).strip()


def parse_action(response_text: str) -> dict:
    """Extract a JSON action from the model's response."""
    try:
        # Try direct JSON parse
        return json.loads(response_text)
    except json.JSONDecodeError:
        pass

    # Try to find JSON in the response
    import re
    match = re.search(r'\{[^{}]*\}', response_text, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass

    # Fallback: skip
    return {"action_type": "skip"}


def run_task(client: OpenAI, task_name: str) -> float:
    """Run a single task and return the grade."""
    # Get task description
    tasks_info = call_env("GET", "/tasks")
    task_desc = ""
    for t in tasks_info.get("tasks", []):
        if t["name"] == task_name:
            task_desc = t["description"]
            break

    # Reset environment
    obs = call_env("POST", "/reset", {"task_name": task_name})
    history: List[str] = []

    print(f"\n{'='*50}")
    print(f"Task: {task_name} — {task_desc}")
    print(f"{'='*50}")

    for step in range(1, MAX_STEPS + 1):
        if not obs.get("current_email") and obs.get("remaining_emails", 0) == 0:
            print(f"  Inbox empty at step {step}. Done.")
            break

        user_prompt = build_user_prompt(task_name, task_desc, obs, history, step)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]

        try:
            response_text = None
            for attempt in range(3):
                try:
                    completion = client.chat.completions.create(
                        model=MODEL_NAME,
                        messages=messages,
                        temperature=TEMPERATURE,
                        max_tokens=MAX_TOKENS,
                        response_format={"type": "json_object"},
                        stream=False,
                    )
                    response_text = completion.choices[0].message.content or ""
                    break
                except Exception as retry_exc:
                    if "429" in str(retry_exc) and attempt < 2:
                        import time
                        wait = (attempt + 1) * 3
                        print(f"  Rate limited, retrying in {wait}s...")
                        time.sleep(wait)
                    else:
                        raise retry_exc
            if response_text is None:
                response_text = '{"action_type": "skip"}'
        except Exception as exc:
            print(f"  Model error: {exc}. Falling back to skip.")
            response_text = '{"action_type": "skip"}'

        action = parse_action(response_text)
        print(f"  Step {step}: {action.get('action_type', '?')} → ", end="")

        # Execute action
        step_result = call_env("POST", "/step", action)
        obs = step_result.get("observation", step_result)
        done = step_result.get("done", False)

        print(f"{obs.get('message', '')}")
        history.append(f"Step {step}: {action.get('action_type')} → {obs.get('message', '')}")

        if done:
            print(f"  Episode done at step {step}.")
            break

    # Get final grade
    grade = call_env("GET", "/grader")
    score = grade.get("score", 0.0)
    print(f"  📊 Score: {score}")
    return score


def main() -> None:
    if not API_KEY:
        print("WARNING: No API key found. Set HF_TOKEN or API_KEY env var.")
    if not MODEL_NAME:
        print("WARNING: No MODEL_NAME set. Set it to e.g. 'meta-llama/Llama-3.1-8B-Instruct'")

    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    results = {}
    for task_name in TASKS:
        score = run_task(client, task_name)
        results[task_name] = score

    print(f"\n{'='*50}")
    print("Final Results:")
    print(f"{'='*50}")
    for task, score in results.items():
        print(f"  {task:8s} → {score:.4f}")
    avg = sum(results.values()) / len(results)
    print(f"  {'Average':8s} → {avg:.4f}")


if __name__ == "__main__":
    main()
