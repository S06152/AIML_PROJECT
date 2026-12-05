from langchain.agents import create_agent
from src.agents.agents import Agent
from src.guardrails.input_guardrail import PromptInjectionMiddleware, ContentModerationMiddleware
from src.guardrails.output_guardrail import ContentModerationOutputMiddleware, GroundingOutputMiddleware
from src.guardrails.pii import build_pii_middleware
from langchain_core.messages import AIMessage, HumanMessage
from src.models.state import State

class GuardedAgent:

    def __init__(self, tools = None):
        
        # Initialize base agent and LLM
        self.base_agent = Agent()
        
        # Get the LLM instance and tools
        self.llm = self.base_agent._get_base_llm()
        self.tools = self.base_agent._tools

        # Input guardrail agent
        self.input_agent = create_agent(
            model = self.llm,
            tools = [],
            middleware = [
                PromptInjectionMiddleware(),
                ContentModerationMiddleware(),
                build_pii_middleware(apply_to_input = True, apply_to_output = False)
            ]
        )

        # Input guardrail agent
        self.output_agent = create_agent(
            model = self.llm,
            tools = [],
            middleware = [
                ContentModerationOutputMiddleware(),
                GroundingOutputMiddleware(),
                build_pii_middleware(apply_to_input = False, apply_to_output = True)
            ]
        )

    def input_guardrail(self, state:State) -> dict:
        """
        Validate user input.

        Checks:
            1. Prompt injection / jailbreak
            2. Harmful content moderation
            3. Built-in and custom PII / secret redaction

        Returns:
            guardrail_blocked
            guardrail_reason
            question (sanitized if applicable)
            user_message
        """

        result = self.input_agent.invoke(
            {
                "messages": [{"role": "user","content": state["question"]}],
                "guardrail_blocked": False,
                "guardrail_reason": None
            }
        )

        # Read status directly from middleware state
        blocked = result["guardrail_blocked"]
        reason = result["guardrail_reason"]

        if blocked:
            if reason == "prompt_injection":
                message = (
                    "Your request was blocked because it contains "
                    "a potential prompt injection or jailbreak attempt."
                )
            else:
                message = (
                    "I can't assist with this request because it "
                    "contains unsafe or harmful content."
                )

            return {
                "guardrail_blocked": True,
                "messages": [AIMessage(content=message)]
            }

        return {
            "guardrail_blocked": False,
            "question": state["question"]
        }

    def output_guardrail(self, state:State) -> dict:
        """
        Validate user input.

        Checks:
            1. Prompt injection / jailbreak
            2. Harmful content moderation
            3. Built-in and custom PII / secret redaction

        Returns:
            guardrail_blocked
            guardrail_reason
            question (sanitized if applicable)
            user_message
        """

        result = self.input_agent.invoke(
            {
                "messages": [{"role": "system","content": state["messages"]}],
                "guardrail_blocked": False,
                "guardrail_reason": None
            }
        )

        # Read status directly from middleware state
        blocked = result["guardrail_blocked"]
        reason = result["guardrail_reason"]

        if blocked:
            if reason == "prompt_injection":
                message = (
                    "Your request was blocked because it contains "
                    "a potential prompt injection or jailbreak attempt."
                )
            else:
                message = (
                    "I can't assist with this request because it "
                    "contains unsafe or harmful content."
                )

            return {
                "guardrail_blocked": True,
                "messages": [AIMessage(content=message)]
            }

        return {
            "guardrail_blocked": False,
            "messages": state["question"]
        }
		
