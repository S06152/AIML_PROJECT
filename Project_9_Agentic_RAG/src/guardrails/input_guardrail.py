import re
from typing import Any, Optional
from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langgraph.runtime import Runtime
from src.guardrails.config import INJECTION_PATTERNS, HARMFUL_PATTERNS
from src.models.state import State
def is_prompt_injection(text: str) -> bool:
    """Check user input for common prompt injection patterns."""

    return any(re.search(pattern, text, re.IGNORECASE) for pattern in INJECTION_PATTERNS)

def find_harmful_content(text: str) -> Optional[str]:
    """Return harmful-content category if detected."""

    for category, patterns in HARMFUL_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return category

    return None

def get_user_input(state: State) -> Optional[str]:
    """Extract the first human message."""

    for message in state["messages"]:
        if message.type == "human":
            return str(message.content)

    return None

# Prompt Injection / Jailbreak Detection
class PromptInjectionMiddleware(AgentMiddleware):
    """Block prompt injection and jailbreak attempts."""

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: AgentState, runtime: Runtime) -> Optional[dict[str, Any]]:

        user_input = get_user_input(state)

        if not user_input:
            return None

        if is_prompt_injection(user_input):
            return {
                "guardrail_blocked": True,
                "guardrail_reason": "prompt_injection",
                "jump_to": "end"
            }

        return None

# Content Moderation
class ContentModerationMiddleware(AgentMiddleware):
    """Block harmful or unsafe user requests."""

    @hook_config(can_jump_to=["end"])
    def before_agent(self, state: AgentState, runtime: Runtime) -> Optional[dict[str, Any]]:

        user_input = get_user_input(state)

        if not user_input:
            return None

        category = find_harmful_content(user_input)

        if category:
            return {
                "guardrail_blocked": True,
                "guardrail_reason": category,
                "jump_to": "end",
            }

        return None
