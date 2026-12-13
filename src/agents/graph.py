from langgraph.graph import END, StateGraph

from src.agents.nodes.example_node import analyze_node, respond_node, search_node
from src.agents.nodes.guardrail_node import input_guardrail_node, output_guardrail_node
from src.agents.state import AgentState


def route_after_input_guard(state: AgentState) -> str:
    """Nếu bị chặn bởi input guardrail thì kết thúc ngay lập tức."""
    if state.get("guardrail_blocked"):
        return END
    return "analyze"


def should_continue(state: AgentState) -> str:
    """Route based on whether an error occurred during analysis."""
    if state.get("error"):
        return END
    return "search"


def build_graph() -> StateGraph:
    graph = StateGraph(AgentState)

    # Add nodes
    graph.add_node("input_guardrail", input_guardrail_node)
    graph.add_node("analyze", analyze_node)
    graph.add_node("search", search_node)
    graph.add_node("respond", respond_node)
    graph.add_node("output_guardrail", output_guardrail_node)

    # Add edges
    graph.set_entry_point("input_guardrail")
    graph.add_conditional_edges("input_guardrail", route_after_input_guard)
    graph.add_conditional_edges("analyze", should_continue)
    graph.add_edge("search", "respond")
    graph.add_edge("respond", "output_guardrail")
    graph.add_edge("output_guardrail", END)

    return graph.compile()


agent = build_graph()

