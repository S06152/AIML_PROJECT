import re
from typing import Any, Optional
from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config
from langgraph.runtime import Runtime
from langchain_core.messages import HumanMessage, AIMessage
from src.guardrails.config import INJECTION_PATTERNS, HARMFUL_PATTERNS

def is_prompt_injection(text: str) -> bool:
    """Check user input for common prompt injection patterns."""

    text = text.lower()

    return any(re.search(pattern, text, re.IGNORECASE) for pattern in INJECTION_PATTERNS)

def find_harmful_content(text: str) -> Optional[str]:
    """Return harmful-content category if detected."""

    for category, patterns in HARMFUL_PATTERNS.items():
        for pattern in patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return category

    return None

# Prompt Injection / Jailbreak Detection
class PromptInjectionMiddleware(AgentMiddleware):
    """Block prompt injection / jailbreak attempts."""

    @hook_config(can_jump_to=["end"])
    def before_model(self,state: AgentState,runtime: Runtime) -> Optional[dict[str, Any]]:

        # Get the first user message
        if not state["messages"]:
            return None

        first_message = state["messages"][0]

        if first_message.type != "human":
            return None

        user_input = str(first_message.content.lower())

        if is_prompt_injection(user_input):
            return {
                    "messages": [{
                        "role": "assistant",
                        "content": "Your request was blocked because it contains a potential prompt injection or jailbreak attempt."
                    }],
                    "jump_to": "end"
                }

        return None

# Content Moderation
class ContentModerationMiddleware(AgentMiddleware):
    """Block obvious harmful user requests."""

    @hook_config(can_jump_to=["end"])
    def before_model(self,state: AgentState,runtime: Runtime) -> Optional[dict[str, Any]]:

        # Get the first user message
        if not state["messages"]:
            return None

        first_message = state["messages"][0]

        if first_message.type != "human":
            return None

        user_input = str(first_message.content.lower())

        category = find_harmful_content(user_input)

        if category:

            return {
                "messages": [
                    {
                        "role": "assistant",
                        "content": "I can't assist with this request because it contains unsafe or harmful content."
                    }
                ],
                "jump_to": "end",
            }

        return None
