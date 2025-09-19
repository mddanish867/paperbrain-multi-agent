from langgraph.graph import StateGraph, END
from typing import TypedDict, List
from langchain_core.messages import HumanMessage, AIMessage
from .agents import researcher, analyst, fact_checker, visualizer, writer

class AgentState(TypedDict):
    messages: List[HumanMessage]
    history: str
    visuals: List[str]  # Base64-encoded images
    sources: List[dict]  # e.g., [{"url": "https://example.com", "snippet": "Brief desc"}]
    confidence: float   # 0-1 reliability score

def researcher_node(state: AgentState):
    history = state.get("history", "")
    result = researcher.invoke({
        "messages": state["messages"],
        "agent_history": history
    })
    new_history = history + f"\nResearcher: {result['output']}"
    return {"history": new_history}

def analyst_node(state: AgentState):
    history = state.get("history", "")
    result = analyst.invoke({
        "messages": [HumanMessage(content=history)],
        "agent_history": ""
    })
    new_history = history + f"\nAnalyst: {result['output']}"
    return {"history": new_history}

def fact_checker_node(state: AgentState):
    history = state.get("history", "")
    result = fact_checker.invoke({
        "messages": [HumanMessage(content=history)],
        "agent_history": ""
    })
    output = result['output']
    # Mock parsing: Assume output includes "Confidence: 0.85" and sources
    confidence = 0.5  # Default; parse from output if possible
    if "Confidence:" in output:
        try:
            confidence = float(output.split("Confidence:")[1].strip().split()[0])
        except:
            pass
    new_sources = state.get("sources", []) + [{"url": "example.com", "snippet": "Parsed source"}]  # Parse real sources from output
    new_history = history + f"\nFact Checker: {output}"
    return {"history": new_history, "confidence": confidence, "sources": new_sources}

def visualizer_node(state: AgentState):
    history = state.get("history", "")
    try:
        result = visualizer.invoke({
            "messages": [HumanMessage(content=history)],
            "agent_history": ""
        })
        output = result['output']
        new_visuals = state.get("visuals", [])
        # Attempt to parse tool call results for base64 images
        if "base64" in output:  # Simplified parsing; improve in production
            new_visuals.append(output.split("base64:")[1].strip())  # Example extraction
        elif "No data available" in output:
            pass  # No visuals to add
        else:
            print(f"Warning: Unexpected output from visualizer: {output}")
        new_history = history + f"\nVisualizer: {output}"
        return {"history": new_history, "visuals": new_visuals}
    except Exception as e:
        print(f"Error in visualizer_node: {e}")
        new_history = history + "\nVisualizer: Error generating visuals. Please ensure data is in a valid format."
        return {"history": new_history, "visuals": state.get("visuals", [])}

def writer_node(state: AgentState):
    history = state.get("history", "")
    result = writer.invoke({
        "messages": [HumanMessage(content=history)],
        "agent_history": ""
    })
    return {
        "messages": [AIMessage(content=result["output"])],
        "history": history + f"\nWriter: {result['output']}"
    }

workflow = StateGraph(state_schema=AgentState)
workflow.add_node("researcher", researcher_node)
workflow.add_node("analyst", analyst_node)
workflow.add_node("fact_checker", fact_checker_node)
workflow.add_node("visualizer", visualizer_node)
workflow.add_node("writer", writer_node)

workflow.add_edge("researcher", "analyst")
workflow.add_edge("analyst", "fact_checker")
workflow.add_edge("fact_checker", "visualizer")
workflow.add_edge("visualizer", "writer")
workflow.add_edge("writer", END)

workflow.set_entry_point("researcher")

graph = workflow.compile()