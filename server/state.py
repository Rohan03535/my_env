from .models import Observation, Action, Reward, Email
from .tasks import TASKS
from typing import Dict, Any, List

class EnvState:
    def __init__(self):
        self.current_task_name = "easy"
        self.task = TASKS["easy"]
        self.steps = 0
        self.queue: List[Email] = []
        self.action_history: List[Action] = []
        self.processed_emails: Dict[str, Dict[str, Any]] = {}
        self.done = False
        
    def reset(self, task_name: str = "easy") -> Observation:
        if task_name not in TASKS:
            task_name = "easy"
        self.current_task_name = task_name
        self.task = TASKS[task_name]
        self.steps = 0
        self.queue = list(self.task.initial_emails)
        self.action_history = []
        self.processed_emails = {}
        self.done = False
        
        for email in self.queue:
            self.processed_emails[email.id] = {}
            
        return self.get_observation("Environment reset.")
        
    def get_observation(self, msg: str = "") -> Observation:
        current = self.queue[0] if self.queue else None
        return Observation(
            current_email=current,
            remaining_emails=len(self.queue),
            message=msg
        )
        
    def get_state(self) -> Dict[str, Any]:
        return {
            "task": self.current_task_name,
            "steps": self.steps,
            "processed_emails": self.processed_emails,
            "done": self.done
        }
        
    def step(self, action: Action) -> tuple[Observation, Reward, bool, Dict[str, Any]]:
        self.steps += 1
        self.action_history.append(action)
        
        if self.done:
            return self.get_observation("Episode already done"), Reward(value=0.0, reason="Done"), True, self.get_state()
            
        if not self.queue:
            self.done = True
            return self.get_observation("No more emails"), Reward(value=0.0, reason="Queue empty"), True, self.get_state()
            
        current = self.queue[0]
        cid = current.id
        msg = ""
        reward_val = 0.0
        reward_reason = ""
        
        if action.action_type == "categorize":
            self.processed_emails[cid]["category"] = action.category
            msg = f"Categorized as {action.category}"
            reward_val = 0.1
            reward_reason = "Partial progress: categorized"
        elif action.action_type == "route":
            self.processed_emails[cid]["department"] = action.department
            msg = f"Routed to {action.department}"
            reward_val = 0.1
            reward_reason = "Partial progress: routed"
        elif action.action_type == "draft_reply":
            self.processed_emails[cid]["reply_text"] = action.reply_text
            msg = f"Drafted reply"
            reward_val = 0.1
            reward_reason = "Partial progress: drafted reply"
        elif action.action_type == "archive":
            self.processed_emails[cid]["archived"] = True
            self.queue.pop(0)
            msg = "Archived email"
            reward_val = 0.2
            reward_reason = "Email effectively archived"
        elif action.action_type == "skip":
            self.queue.pop(0)
            msg = "Skipped email"
            reward_val = -0.1
            reward_reason = "Penalized for skipping"
            
        if self.steps >= self.task.max_steps:
            self.done = True
            msg += " Max steps reached."
            
        if not self.queue:
            self.done = True
            
        obs = self.get_observation(msg)
        return obs, Reward(value=reward_val, reason=reward_reason), self.done, self.get_state()
        
    def grade(self) -> float:
        return self.task.grade(self.action_history, self.get_state())

env = EnvState()
