from langchain.agents import create_agent
from src.agents.agents import Agent
from src.guardrails.input_guardrail import PromptInjectionMiddleware, ContentModerationMiddleware
from src.guardrails.output_guardrail import ContentModerationOutputMiddleware, GroundingOutputMiddleware
from src.guardrails.pii import build_pii_middleware
from langchain_core.messages import AIMessage

class GuardedAgent:

    def __init__(self, tools = None, model_name = None):

        self.tools = tools or []
        self.model_name = model_name

        # Initialize base agent and LLM
        self.base_agent = Agent()

        # Get the LLM instance
        self.llm = self.base_agent._get_base_llm()

        # Register all guardrails
        self.middleware = self._register_middleware()

        # Create guarded LangChain agent
        self.agent = create_agent(
            model = self.llm,
            tools = self.tools,
            middleware = self.middleware,
        )

    def _register_middleware(self):

        middleware = [

            # INPUT GUARDRAIL 1: Prompt injection / jailbreak detection.
            PromptInjectionMiddleware(),

            # INPUT GUARDRAIL 2:Harmful content moderation.
            ContentModerationMiddleware(),

            # INPUT + OUTPUT GUARDRAIL: Built-in and custom PII / secret redaction.
            *build_pii_middleware(),

            # OUTPUT GUARDRAIL 1:Content moderation.
            ContentModerationOutputMiddleware(),

            # OUTPUT GUARDRAIL 2: Grounding validation.
            GroundingOutputMiddleware(),
        ]

        return middleware

    def invoke(self, messages):

        response = self.agent.invoke({"messages": messages})
        return response

    def run(self, query):

        result =  self.invoke([{"role": "user","content": query}])

        if isinstance(result, AIMessage):
                return result.content
        
        return "No response generated."

		
