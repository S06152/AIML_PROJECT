import sys
from src.utils.logger import logging
from src.utils.exception import CustomException
from typing import Any, Optional
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from src.agents.agents import Agent
from src.models.state import State
from src.guardrails.agent_guardrail import GuardedAgent
from src.vectorstore.query_rewriter import QueryRewriter
import warnings
warnings.filterwarnings("ignore")

class GraphBuilder:
    """
    Build and execute the Agentic RAG workflow.

    Available tools:
        - vector_db_retriever
        - wikipedia_search
        - arxiv_search
        - tavily_web_search
    """

    def __init__(self, retriever=None, user_controls: dict = None) -> None:
        try:
            logging.info("Initializing GraphBuilder.")

            self._tool_call = Agent(retriever = retriever)
            self._compiled_graph: Optional[Any] = None
            self._guarded_agent = GuardedAgent(user_controls = user_controls or {})
            self._input_guardrail_node = self._guarded_agent.input_guardrail
            self._output_guardrail_node = self._guarded_agent.output_guardrail

            logging.info("GraphBuilder initialized successfully.")

        except Exception as e:
            logging.exception("Failed to initialize GraphBuilder.")
            raise CustomException(e, sys)

    def build_graph(self):
        """
        Build and compile the LangGraph workflow.
        """

        try:
            if self._compiled_graph is not None:
                logging.info("Returning cached workflow graph.")
                return self._compiled_graph

            logging.info("Building workflow graph.")

            graph = StateGraph(State)
            
            graph.add_node("input_guardrail",self._input_guardrail_node)
            graph.add_node("input_query_enhancement",self.input_query_enhancement_node)
            graph.add_node("tool_calling_llm", self._tool_call.tool_calling_llm)
            graph.add_node("tools", ToolNode(self._tool_call._tools))
            graph.add_node("output_guardrail", self._output_guardrail_node)

            graph.add_edge(START, "input_guardrail")
            graph.add_conditional_edges("input_guardrail",self._route_after_input,{"blocked": END,"continue": "input_query_enhancement"})
            graph.add_edge("input_query_enhancement", "tool_calling_llm")
            graph.add_conditional_edges("tool_calling_llm", tools_condition,{"tools": "tools", "__end__":"output_guardrail"})
            graph.add_edge("tools", "tool_calling_llm")
            graph.add_edge("output_guardrail", END)

            self._compiled_graph = graph.compile()

            logging.info("Workflow graph compiled successfully.")

            return self._compiled_graph

        except Exception as e:
            logging.exception("Error while building workflow graph.")
            raise CustomException(e, sys)

    def execute(self, graph, query: str, user_controls: dict = None) -> tuple[str, str]:
        """
        Execute the Agentic RAG workflow.

        Args:
            graph: Compiled LangGraph workflow.
            query (str): User query.
            user_controls (dict): User configuration settings.

        Returns:
            tuple:
                (
                    final_response,
                    tool_name
                )
        """

        try:
            logging.info("Starting workflow execution | Query = '%s'", query )

            initial_state = {
                "messages": [HumanMessage(content = query)],
                "question": query,
                "guardrail_blocked": False,
                "guardrail_reason": None,
                "rewritten_queries": [],
                "user_controls": user_controls or {},
                "final_answer": ""
            }

            final_state = graph.invoke(initial_state, config = {"recursion_limit": 10})
            response = final_state.get("final_answer", "")
            messages = final_state.get("messages", [])
            rewritten_queries = final_state.get("rewritten_queries", [])

            tool_name = self._extract_tool_name(messages)
            # Use the output-guardrail answer (PII redacted); fall back to raw LLM answer only if empty
            response = final_state.get("final_answer") or self._extract_final_response(messages)

            logging.info("Workflow completed successfully. Tool Used: %s", tool_name if tool_name else "None")

            return response, tool_name, rewritten_queries

        except Exception as e:
            logging.exception("Workflow execution failed.")
            raise CustomException(e, sys)

    @staticmethod
    def _extract_tool_name(messages) -> str:
        """
        Extract tool name from workflow messages.
        """

        for msg in messages:
            if(hasattr(msg, "tool_calls") and msg.tool_calls):
                return msg.tool_calls[0].get("name", "")

            if (hasattr(msg, "type") and msg.type == "tool" and hasattr(msg, "name")):
                return msg.name

        return ""

    @staticmethod
    def _extract_final_response(messages) -> str:
        """
        Extract the final AI response.
        """

        for msg in reversed(messages):
            if isinstance(msg, AIMessage):
                if (hasattr(msg, "tool_calls") and msg.tool_calls):
                    continue

                return msg.content

        return ""
    
    def _route_after_input(self, state: State) -> str:
        """
        Decide whether to stop or continue the workflow.

        Returns:
            blocked  -> END
            continue -> input_query_enhancement
        """
        if state["guardrail_blocked"]:

            logging.warning("Input guardrail blocked the request. Stopping workflow.")

            return "blocked"

        logging.info("Input guardrail passed. Continuing query enhancement.")

        return "continue"

    def input_query_enhancement_node(self, state: State) -> dict:
        try:
            rewriter = QueryRewriter(state["user_controls"])
            result = rewriter.rewrite(state["question"])

            if isinstance(result, dict):
                queries = result.get("rewritten_queries", [])
            elif isinstance(result, str):
                queries = [result]
            elif isinstance(result, list):
                queries = result
            else:
                queries = []

            if isinstance(queries, str):
                queries = [queries]

            queries = [
                query.strip()
                for query in queries
                if isinstance(query, str) and query.strip()
            ]

            if not queries:
                queries = [state["question"]]

            return {
                "rewritten_queries": queries
            }

        except Exception:
            logging.exception("Query enhancement failed.")

            return {
                "rewritten_queries": [state["question"]]
            }
