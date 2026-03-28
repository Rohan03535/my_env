from pydantic import BaseModel, Field
from typing import Optional, Literal, Dict, Any

class Email(BaseModel):
    id: str
    sender: str
    subject: str
    body: str
    timestamp: str

class Observation(BaseModel):
    current_email: Optional[Email] = Field(None, description="The current email to process. Null if inbox is empty.")
    remaining_emails: int = Field(0, description="Number of emails left in the inbox queue.")
    message: str = Field("", description="A message describing the last action's result or current state.")

class Action(BaseModel):
    action_type: Literal["categorize", "route", "draft_reply", "archive", "skip"] = Field(
        ..., description="The type of action to take on the current email. 'skip' goes to the next email. 'archive' removes it."
    )
    category: Optional[str] = Field(None, description="Category to assign. E.g., 'Support', 'Sales', 'Billing'. Used with 'categorize'.")
    department: Optional[str] = Field(None, description="Department to route to. E.g., 'Tech Support', 'Sales Team', 'Refunds'. Used with 'route'.")
    reply_text: Optional[str] = Field(None, description="Draft message to reply with. Used with 'draft_reply'.")

class Reward(BaseModel):
    value: float = Field(0.0, description="Reward value between 0.0 and 1.0.")
    reason: str = Field("", description="Explanation for the reward.")

class StepResponse(BaseModel):
    observation: Observation
    reward: Reward
    done: bool
    info: Dict[str, Any]
