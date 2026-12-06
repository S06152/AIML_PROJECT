from typing import Optional, List
from langchain.agents import create_agent, AgentState
from src.agents.agents import Agent
from src.guardrails.input_guardrail import PromptInjectionMiddleware, ContentModerationMiddleware
from src.guardrails.output_guardrail import ContentModerationOutputMiddleware, GroundingOutputMiddleware
from src.guardrails.pii import build_pii_middleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from src.models.state import State

class GuardrailAgentState(AgentState):
    guardrail_blocked: bool
    guardrail_reason: Optional[str]
    answer_to_validate: Optional[str]
    tool_evidence: List[str]

class GuardedAgent:

    def __init__(self, tools = None, user_controls: dict = None):
        
        # Initialize base agent and LLM
        self.base_agent = Agent()
        
        # Get the LLM instance (configured from the request's user_controls) and tools
        self.llm = self.base_agent._get_base_llm(user_controls or {})
        self.tools = self.base_agent._tools

        # Input guardrail agent
        self.input_agent = create_agent(
            model = self.llm,
            tools = [],
            state_schema = GuardrailAgentState,
            middleware = [
                PromptInjectionMiddleware(),
                ContentModerationMiddleware(),
                *build_pii_middleware(apply_to_input = True, apply_to_output = False)
            ]
        )

        # Input guardrail agent
        self.output_agent = create_agent(
            model = self.llm,
            tools = [],
            state_schema = GuardrailAgentState,
            middleware = [
                ContentModerationOutputMiddleware(),
                GroundingOutputMiddleware(judge = self.llm),
                # apply_to_input=True: the answer is passed in as a HumanMessage, so PIIMiddleware
                # must run on the input to redact the original answer text.
                *build_pii_middleware(apply_to_input = True, apply_to_output = True)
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
                "messages": [HumanMessage(content = state["question"])],
                "guardrail_blocked": False,
                "guardrail_reason": None,
                "answer_to_validate": None,
                "tool_evidence": []
            }
        )

        # Read status directly from middleware state
        blocked = result.get("guardrail_blocked", False)
        reason = result.get("guardrail_reason")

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
                "guardrail_reason": reason,
                "final_answer": message
            }

        return {
            "guardrail_blocked": False,
            "guardrail_reason": None
        }

    def output_guardrail_not_used(self, state:State) -> dict:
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
        # Find final AI response
        final_message = None

        result = self.output_agent.invoke(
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


    def output_guardrail(self, state: State) -> dict:

        # Get final LLM response
        answer = next(
            (
                str(msg.content)
                for msg in reversed(state["messages"])
                if isinstance(msg, AIMessage) and not msg.tool_calls
            ),
            None
        )

        if not answer:
            return {
                "guardrail_blocked": True,
                "guardrail_reason": "missing_response",
                "final_answer": "No valid response was generated."
            }

        # Collect tool evidence for grounding validation
        evidence = [
            str(msg.content)
            for msg in state["messages"]
            if isinstance(msg, ToolMessage)
        ]

        # Validate LLM response
        result = self.output_agent.invoke({
            "messages": [HumanMessage(content=answer)],
            "answer_to_validate": answer,
            "tool_evidence": evidence,
            "guardrail_blocked": False,
            "guardrail_reason": None
        })

        # Check validation result
        if result.get("guardrail_blocked", False):
            return {
                "guardrail_blocked": True,
                "guardrail_reason": result.get("guardrail_reason"),
                "final_answer": "The response was blocked by output guardrails."
            }

        # Get the original answer after PII middleware processing
        # (the redacted answer is the HumanMessage we passed in, not the guard LLM's reply)
        approved_answer = next(
            (
                str(msg.content)
                for msg in reversed(result.get("messages", []))
                if isinstance(msg, HumanMessage)
            ),
            None
        )

        return {
            "guardrail_blocked": not bool(approved_answer),
            "guardrail_reason": None if approved_answer else "missing_response",
            "final_answer": approved_answer or "No valid response was generated."
        }
		
