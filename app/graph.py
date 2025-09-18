from langgraph.graph import StateGraph, END
from typing import TypedDict, List
from langchain_core.messages import HumanMessage, AIMessage
from .agents import researcher, analyst, writer

class AgentState(TypedDict):
    messages: List[HumanMessage]
    history: str

def researcher_node(state: AgentState):
    # Ensure history exists, default to empty string if missing
    history = state.get("history", "")
    result = researcher.invoke({
        "messages": state["messages"], 
        "agent_history": history
    })
    new_history = history + f"\nResearcher: {result['output']}"
    return {"history": new_history}

def analyst_node(state: AgentState):
    # Ensure history exists
    history = state.get("history", "")
    result = analyst.invoke({
        "messages": [HumanMessage(content=history)], 
        "agent_history": ""
    })
    new_history = history + f"\nAnalyst: {result['output']}"
    return {"history": new_history}

def writer_node(state: AgentState):
    # Ensure history exists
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
workflow.add_node("writer", writer_node)

workflow.add_edge("researcher", "analyst")
workflow.add_edge("analyst", "writer")
workflow.add_edge("writer", END)

workflow.set_entry_point("researcher")

graph = workflow.compile()