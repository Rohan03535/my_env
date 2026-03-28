# OpenEnv Email Triage Environment

This is a real-world task environment for the Meta openenv x PyTorch x Huggingface hackathon. 

## Environment Description & Motivation
This environment models an **Email Triage System**. Customer support agents and assistants often spend hours categorizing, routing, and drafting initial responses to inbound emails based on predefined context or rules. This environment allows Reinforcement Learning agents to step into that workflow, manipulating an active inbox queue with multiple actions.

## Action & Observation Spaces
- **Observation Space (Pydantic models.Observation)**:
  - `current_email`: Details of the email currently waiting (sender, subject, body).
  - `remaining_emails`: The queue length of the inbox.
  - `message`: Previous action's feedback.

- **Action Space (Pydantic models.Action)**:
  - `action_type`: categorize, route, draft_reply, archive, skip
  - `category`: Used to classify the email.
  - `department`: Used to forward to specific teams.
  - `reply_text`: Draft generation content.

## Setup & Usage Instructions
1. Clone this repository.
2. Build the Docker container: `docker build -t email_triage_env .`
3. Run the Docker container: `docker run -p 7860:7860 email_triage_env`
4. Access endpoints like `http://localhost:7860/tasks` and `http://localhost:7860/step`.

## Tasks and Graders
We define 3 deterministic tasks graded programmatically:
1. **Easy Task**: Categorize an email as 'Tech Support' and archive it. (Score: 0.0 - 1.0)
2. **Medium Task**: Route an email to 'Billing', draft a reply containing 'processing', and archive it. (Score: 0.0 - 1.0)
3. **Hard Task**: Triage an inbox queue of 3 distinct emails (A spam email, a CEO email, and a password reset). Perform appropriate disjoint sets of actions sequentially. (Score: 0.0 - 1.0)

## Baseline
A baseline inference engine is provided via `baseline.py`.
To run the baseline and reproduce scores:
`export OPENAI_API_KEY="your-key"`
`python baseline.py`
This natively wraps the FastAPI environment to return task scores.
