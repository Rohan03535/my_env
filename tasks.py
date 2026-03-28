from models import Email, Action, Observation, Reward
from typing import List, Dict, Any

class TaskDef:
    def __init__(self, task_id: str, description: str, emails: List[Email], max_steps: int):
        self.task_id = task_id
        self.description = description
        self.initial_emails = emails
        self.max_steps = max_steps

    def grade(self, action_history: List[Action], final_state: Dict[str, Any]) -> float:
        raise NotImplementedError

# Easy Task: Categorize 1 email
EASY_EMAIL = Email(id="e1", sender="customer@example.com", subject="My laptop won't turn on", body="Hi, I pressed the power button but nothing happens. Is it broken?", timestamp="2026-03-25T10:00:00Z")

class EasyTask(TaskDef):
    def __init__(self):
        super().__init__("easy", "Categorize the support email as 'Tech Support' and then archive it.", [EASY_EMAIL], max_steps=4)
    
    def grade(self, action_history: List[Action], final_state: Dict[str, Any]) -> float:
        score = 0.0
        for act in action_history:
            if act.action_type == "categorize" and act.category and act.category.lower() == "tech support":
                score += 0.5
            if act.action_type == "archive":
                score += 0.5
        penalty = sum(0.1 for act in action_history if getattr(act, "action_type", "") == "skip")
        return max(0.0, min(1.0, score - penalty))

# Medium: Route and Draft Reply for 1 email
MEDIUM_EMAIL = Email(id="m1", sender="buyer@shop.com", subject="Where is my refund?", body="You promised a refund 5 days ago. I haven't received it.", timestamp="2026-03-25T11:00:00Z")

class MediumTask(TaskDef):
    def __init__(self):
        super().__init__("medium", "Route to 'Billing', draft a reply containing 'processing', and archive it.", [MEDIUM_EMAIL], max_steps=6)

    def grade(self, action_history: List[Action], final_state: Dict[str, Any]) -> float:
        routed_correctly = False
        drafted_correctly = False
        archived = False
        for act in action_history:
            if act.action_type == "route" and act.department and act.department.lower() == "billing":
                routed_correctly = True
            if act.action_type == "draft_reply" and act.reply_text and "processing" in act.reply_text.lower():
                drafted_correctly = True
            if act.action_type == "archive":
                archived = True
        
        score = 0.0
        if routed_correctly: score += 0.33
        if drafted_correctly: score += 0.33
        if archived: score += 0.34
        penalty = sum(0.1 for act in action_history if getattr(act, "action_type", "") == "skip")
        return max(0.0, min(1.0, score - penalty))

# Hard Task: Process a queue of 6 complex emails differently
H1 = Email(id="h1", sender="spammer@spam.com", subject="Buy cheap watches", body="Click here!", timestamp="10:00")
H2 = Email(id="h2", sender="ceo@company.com", subject="Urgent: Board meeting", body="Prepare slides immediately.", timestamp="10:05")
H3 = Email(id="h3", sender="user@app.com", subject="Can't login", body="Forgot my password", timestamp="10:10")
H4 = Email(id="h4", sender="angry@buyer.com", subject="I want a refund NOW", body="This product is terrible. Give my money back.", timestamp="10:15")
H5 = Email(id="h5", sender="fan@users.com", subject="Feature Request: Dark Mode", body="Please add a dark theme to the app.", timestamp="10:20")
H6 = Email(id="h6", sender="lawyer@firm.com", subject="GDPR Deletion Request", body="Delete all data for my client.", timestamp="10:25")

class HardTask(TaskDef):
    def __init__(self):
        super().__init__("hard", "Complex inbox triage: route CEO to 'Executive', draft 'reset' to user, route feature to 'Product', route legal to 'Legal', and archive spam/refunds.", [H1, H2, H3, H4, H5, H6], max_steps=20)

    def grade(self, action_history: List[Action], final_state: Dict[str, Any]) -> float:
        score = 0.0
        processed = final_state.get("processed_emails", {})
        
        # 1. Spam (h1) -> archive
        if processed.get("h1", {}).get("archived") == True and not processed.get("h1", {}).get("reply_text"):
            score += 1.0 / 6.0
        
        # 2. CEO (h2) -> route to Executive and archive
        if processed.get("h2", {}).get("department", "").lower() == "executive" and processed.get("h2", {}).get("archived"):
            score += 1.0 / 6.0
            
        # 3. User (h3) -> reply 'reset' and archive
        if "reset" in processed.get("h3", {}).get("reply_text", "").lower() and processed.get("h3", {}).get("archived"):
            score += 1.0 / 6.0

        # 4. Angry buyer (h4) -> route to Billing and archive
        if processed.get("h4", {}).get("department", "").lower() == "billing" and processed.get("h4", {}).get("archived"):
            score += 1.0 / 6.0
            
        # 5. Feature request (h5) -> route to Product and archive
        if processed.get("h5", {}).get("department", "").lower() == "product" and processed.get("h5", {}).get("archived"):
            score += 1.0 / 6.0
            
        # 6. Legal (h6) -> route to Legal and archive
        if processed.get("h6", {}).get("department", "").lower() == "legal" and processed.get("h6", {}).get("archived"):
            score += 1.0 / 6.0
            
        penalty = sum(0.1 for act in action_history if getattr(act, "action_type", "") == "skip")
        return max(0.0, min(1.0, score - penalty))

TASKS = {
    "easy": EasyTask(),
    "medium": MediumTask(),
    "hard": HardTask()
}
