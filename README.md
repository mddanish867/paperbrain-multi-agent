# How the Multi-Agent System Works

I'll break down exactly how this multi-agent system processes a user query and generates a comprehensive report. The system follows a **pipeline architecture** with three specialized agents working together, orchestrated by **LangGraph**.

## Architecture Overview

```
User Query → [Researcher Agent] → [Analyst Agent] → [Writer Agent] → Final Report
     ↓              ↓                ↓               ↓                ↓
   "AI impact"   Search data     Extract insights  Structure        Formatted
                  (DuckDuckGo)    & patterns      content           report
```

## 1. **Entry Point: FastAPI Endpoint**
When a user submits a query through the React frontend or curl:

```python
# In main.py
@app.post("/v1/generate-report")
async def generate_report(query: Query):
    inputs = {
        "messages": [HumanMessage(content=query.query)],  # User's query
        "history": ""  # Empty history to start
    }
    result = graph.invoke(inputs)  # Trigger the LangGraph workflow
    return {"report": result["messages"][-1].content}
```

**What happens**: The query gets wrapped in a `HumanMessage` and passed to the LangGraph workflow.

## 2. **LangGraph Workflow Orchestration**
The `graph.py` defines the workflow using **StateGraph**:

```python
workflow = StateGraph(state_schema=AgentState)
workflow.add_node("researcher", researcher_node)  # Node 1
workflow.add_node("analyst", analyst_node)        # Node 2
workflow.add_node("writer", writer_node)          # Node 3

# Define the execution flow
workflow.add_edge("researcher", "analyst")  # Sequential execution
workflow.add_edge("analyst", "writer")
workflow.add_edge("writer", END)

workflow.set_entry_point("researcher")  # Start here
graph = workflow.compile()
```

**What happens**: LangGraph creates a directed graph where:
- Execution starts at `researcher` node
- Automatically flows to `analyst` → `writer` → `END`
- Each node receives the current `state` and returns an updated `state`

## 3. **State Management**
The system maintains a shared `AgentState` that flows through all agents:

```python
class AgentState(TypedDict):
    messages: List[HumanMessage]  # Conversation history
    history: str                 # Accumulates all agent outputs
```

**How state flows**:
```
Initial State: 
{
    "messages": [HumanMessage("What is AI impact on jobs?")],
    "history": ""
}

After Researcher:
{
    "messages": [...],
    "history": "Researcher: [search results about AI job impact]"
}

After Analyst:
{
    "messages": [...],
    "history": "Researcher: [...] \nAnalyst: [key insights]"
}

After Writer:
{
    "messages": [AIMessage("Final formatted report")],
    "history": "Researcher: [...] \nAnalyst: [...] \nWriter: [full report]"
}
```

## 4. **Agent 1: Researcher (Data Collection)**
**Purpose**: Gather raw information using external tools

```python
def researcher_node(state: AgentState):
    history = state.get("history", "")
    # Pass the original query to the researcher agent
    result = researcher.invoke({
        "messages": state["messages"],  # Original user query
        "agent_history": history
    })
    # Append research findings to history
    new_history = history + f"\nResearcher: {result['output']}"
    return {"history": new_history}
```

**What it does**:
1. **Receives**: Original user query (`state["messages"]`)
2. **Uses**: `DuckDuckGoSearchRun()` tool to search the web
3. **Prompt**: "You are a researcher. Gather relevant information for the query using search tools."
4. **Output**: Raw search results, articles, statistics
5. **Updates**: Adds research findings to the `history`

**Example**:
```
Input: "What is the impact of AI on jobs?"
Researcher Output: 
"According to McKinsey, AI could automate 45% of work activities. World Economic Forum predicts 85 million jobs displaced but 97 million new jobs created by 2025..."
```

## 5. **Agent 2: Analyst (Data Processing)**
**Purpose**: Extract insights and patterns from research

```python
def analyst_node(state: AgentState):
    history = state.get("history", "")
    # Pass accumulated history (research results) to analyst
    result = analyst.invoke({
        "messages": [HumanMessage(content=history)],  # All previous work
        "agent_history": ""
    })
    new_history = history + f"\nAnalyst: {result['output']}"
    return {"history": new_history}
```

**What it does**:
1. **Receives**: Full research history (`history` contains researcher output)
2. **Uses**: Just the Gemini LLM (no external tools needed)
3. **Prompt**: "You are an analyst. Analyze the gathered information and extract key insights."
4. **Output**: Summarized insights, trends, patterns
5. **Updates**: Adds analysis to the `history`

**Example**:
```
Input: Researcher findings about AI job automation
Analyst Output:
"Key Insights:
1. Net positive job creation: 97M new jobs vs 85M displaced
2. High-risk sectors: Manufacturing, retail, transportation
3. Emerging opportunities: AI development, data science, human-AI collaboration
4. Timeline: Most impacts expected by 2025-2030"
```

## 6. **Agent 3: Writer (Report Generation)**
**Purpose**: Format insights into a professional report

```python
def writer_node(state: AgentState):
    history = state.get("history", "")
    # Pass full conversation history to writer
    result = writer.invoke({
        "messages": [HumanMessage(content=history)],  # Everything so far
        "agent_history": ""
    })
    return {
        "messages": [AIMessage(content=result["output"])], 
        "history": history + f"\nWriter: {result['output']}"
    }
```

**What it does**:
1. **Receives**: Complete history (research + analysis)
2. **Uses**: Just the Gemini LLM
3. **Prompt**: "You are a writer. Compile the analysis into a comprehensive, well-structured report with sections like Introduction, Key Findings, Conclusion."
4. **Output**: Formatted report with proper structure
5. **Returns**: Final report as the last message

**Example Output**:
```
# AI Impact on Jobs: 2025 Analysis

## Introduction
Artificial Intelligence is transforming the global workforce...

## Key Findings
### Job Displacement
- 85 million jobs at risk by 2025 (World Economic Forum)
- Manufacturing and retail most affected sectors

### Job Creation
- 97 million new jobs expected in AI-related fields
- Growth in data science, AI ethics, human-AI collaboration

## Conclusion
While AI presents challenges, the net effect is positive...
```

## 7. **Response Flow**
The final state contains the complete report:

```python
# In main.py
result = graph.invoke(inputs)
return {"report": result["messages"][-1].content}  # Extract final writer output
```

**What happens**:
1. LangGraph executes all nodes sequentially
2. Final state has the complete report in `messages[-1].content`
3. FastAPI returns this as JSON to the frontend
4. React app displays the formatted report

## **Visual Execution Flow**

```
┌─────────────────┐    ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│   User Query    │───▶│  Researcher      │───▶│   Analyst        │───▶│   Writer        │───▶│   Final Report
│ "AI impact?"    │    │  • Web search    │    │  • Extract       │    │  • Format        │    │  (JSON response)│    |                  |    |                  |    |                  |
└─────────────────┘    │  • Gather data   │    │    insights      │    │  • Structure     │    └──────────────────┘   |                  |    |                  |    |                  |
                       │  • Raw findings  │    │  • Identify      │    │  • Professional  │
                       │                  │    │    patterns      │    │    report        │
                       └──────────────────┘    └──────────────────┘    └──────────────────┘
                                    │                    │                    │
                                    ▼                    ▼                    ▼
                           ┌─────────────────┐    ┌──────────────────┐    ┌──────────────────┐
                           │  State:         │    │  State:          │    │  State:          │
                           │  history +=     │    │  history +=      │    │  messages +=     │
                           │  research data  │    │  analysis        │    │  final report    │
                           └─────────────────┘    └──────────────────┘    └──────────────────┘
```

## **Key Benefits of This Multi-Agent Approach**

1. **Specialization**: Each agent focuses on one task (research, analysis, writing)
2. **Modularity**: Easy to add/remove agents or modify individual ones
3. **Traceability**: Full `history` shows exactly what each agent contributed
4. **Scalability**: Can add parallel agents (e.g., multiple researchers) or complex routing
5. **Error Isolation**: If one agent fails, others can still provide partial results

## **Why Use LangGraph?**

- **State Management**: Automatically tracks and passes state between nodes
- **Flexible Routing**: Can create complex workflows (conditional routing, loops)
- **Async Support**: Handles concurrent agent execution
- **Debugging**: Built-in visualization and logging of execution paths

This architecture mimics how human teams work: researchers gather data, analysts interpret it, and writers create polished deliverables. Each agent builds on the previous one's work, creating a comprehensive final product.
# How the Multi-Agent System Works

I'll break down exactly how this multi-agent system processes a user query and generates a comprehensive report. The system follows a **pipeline architecture** with three specialized agents working together, orchestrated by **LangGraph**.

## Architecture Overview

```
User Query → [Researcher Agent] → [Analyst Agent] → [Writer Agent] → Final Report
     ↓              ↓                ↓               ↓                ↓
   "AI impact"   Search data     Extract insights  Structure        Formatted
                  (DuckDuckGo)    & patterns      content           report
```

## 1. **Entry Point: FastAPI Endpoint**
When a user submits a query through the React frontend or curl:

```python
# In main.py
@app.post("/v1/generate-report")
async def generate_report(query: Query):
    inputs = {
        "messages": [HumanMessage(content=query.query)],  # User's query
        "history": ""  # Empty history to start
    }
    result = graph.invoke(inputs)  # Trigger the LangGraph workflow
    return {"report": result["messages"][-1].content}
```

**What happens**: The query gets wrapped in a `HumanMessage` and passed to the LangGraph workflow.

## 2. **LangGraph Workflow Orchestration**
The `graph.py` defines the workflow using **StateGraph**:

```python
workflow = StateGraph(state_schema=AgentState)
workflow.add_node("researcher", researcher_node)  # Node 1
workflow.add_node("analyst", analyst_node)        # Node 2
workflow.add_node("writer", writer_node)          # Node 3

# Define the execution flow
workflow.add_edge("researcher", "analyst")  # Sequential execution
workflow.add_edge("analyst", "writer")
workflow.add_edge("writer", END)

workflow.set_entry_point("researcher")  # Start here
graph = workflow.compile()
```

**What happens**: LangGraph creates a directed graph where:
- Execution starts at `researcher` node
- Automatically flows to `analyst` → `writer` → `END`
- Each node receives the current `state` and returns an updated `state`

## 3. **State Management**
The system maintains a shared `AgentState` that flows through all agents:

```python
class AgentState(TypedDict):
    messages: List[HumanMessage]  # Conversation history
    history: str                 # Accumulates all agent outputs
```

**How state flows**:
```
Initial State: 
{
    "messages": [HumanMessage("What is AI impact on jobs?")],
    "history": ""
}

After Researcher:
{
    "messages": [...],
    "history": "Researcher: [search results about AI job impact]"
}

After Analyst:
{
    "messages": [...],
    "history": "Researcher: [...] \nAnalyst: [key insights]"
}

After Writer:
{
    "messages": [AIMessage("Final formatted report")],
    "history": "Researcher: [...] \nAnalyst: [...] \nWriter: [full report]"
}
```

## 4. **Agent 1: Researcher (Data Collection)**
**Purpose**: Gather raw information using external tools

```python
def researcher_node(state: AgentState):
    history = state.get("history", "")
    # Pass the original query to the researcher agent
    result = researcher.invoke({
        "messages": state["messages"],  # Original user query
        "agent_history": history
    })
    # Append research findings to history
    new_history = history + f"\nResearcher: {result['output']}"
    return {"history": new_history}
```

**What it does**:
1. **Receives**: Original user query (`state["messages"]`)
2. **Uses**: `DuckDuckGoSearchRun()` tool to search the web
3. **Prompt**: "You are a researcher. Gather relevant information for the query using search tools."
4. **Output**: Raw search results, articles, statistics
5. **Updates**: Adds research findings to the `history`

**Example**:
```
Input: "What is the impact of AI on jobs?"
Researcher Output: 
"According to McKinsey, AI could automate 45% of work activities. World Economic Forum predicts 85 million jobs displaced but 97 million new jobs created by 2025..."
```

## 5. **Agent 2: Analyst (Data Processing)**
**Purpose**: Extract insights and patterns from research

```python
def analyst_node(state: AgentState):
    history = state.get("history", "")
    # Pass accumulated history (research results) to analyst
    result = analyst.invoke({
        "messages": [HumanMessage(content=history)],  # All previous work
        "agent_history": ""
    })
    new_history = history + f"\nAnalyst: {result['output']}"
    return {"history": new_history}
```

**What it does**:
1. **Receives**: Full research history (`history` contains researcher output)
2. **Uses**: Just the Gemini LLM (no external tools needed)
3. **Prompt**: "You are an analyst. Analyze the gathered information and extract key insights."
4. **Output**: Summarized insights, trends, patterns
5. **Updates**: Adds analysis to the `history`

**Example**:
```
Input: Researcher findings about AI job automation
Analyst Output:
"Key Insights:
1. Net positive job creation: 97M new jobs vs 85M displaced
2. High-risk sectors: Manufacturing, retail, transportation
3. Emerging opportunities: AI development, data science, human-AI collaboration
4. Timeline: Most impacts expected by 2025-2030"
```

## 6. **Agent 3: Writer (Report Generation)**
**Purpose**: Format insights into a professional report

```python
def writer_node(state: AgentState):
    history = state.get("history", "")
    # Pass full conversation history to writer
    result = writer.invoke({
        "messages": [HumanMessage(content=history)],  # Everything so far
        "agent_history": ""
    })
    return {
        "messages": [AIMessage(content=result["output"])], 
        "history": history + f"\nWriter: {result['output']}"
    }
```

**What it does**:
1. **Receives**: Complete history (research + analysis)
2. **Uses**: Just the Gemini LLM
3. **Prompt**: "You are a writer. Compile the analysis into a comprehensive, well-structured report with sections like Introduction, Key Findings, Conclusion."
4. **Output**: Formatted report with proper structure
5. **Returns**: Final report as the last message

**Example Output**:
```
# AI Impact on Jobs: 2025 Analysis

## Introduction
Artificial Intelligence is transforming the global workforce...

## Key Findings
### Job Displacement
- 85 million jobs at risk by 2025 (World Economic Forum)
- Manufacturing and retail most affected sectors

### Job Creation
- 97 million new jobs expected in AI-related fields
- Growth in data science, AI ethics, human-AI collaboration

## Conclusion
While AI presents challenges, the net effect is positive...
```

## 7. **Response Flow**
The final state contains the complete report:

```python
# In main.py
result = graph.invoke(inputs)
return {"report": result["messages"][-1].content}  # Extract final writer output
```

**What happens**:
1. LangGraph executes all nodes sequentially
2. Final state has the complete report in `messages[-1].content`
3. FastAPI returns this as JSON to the frontend
4. React app displays the formatted report

## **Visual Execution Flow**

```
┌─────────────────┐    ┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│   User Query    │───▶│  Researcher      │───▶│   Analyst        │───▶│   Writer        │───▶│   Final Report
│ "AI impact?"    │    │  • Web search    │    │  • Extract       │    │  • Format        │    │  (JSON response)│    |                  |    |                  |    |                  |
└─────────────────┘    │  • Gather data   │    │    insights      │    │  • Structure     │    └──────────────────┘   |                  |    |                  |    |                  |
                       │  • Raw findings  │    │  • Identify      │    │  • Professional  │
                       │                  │    │    patterns      │    │    report        │
                       └──────────────────┘    └──────────────────┘    └──────────────────┘
                                    │                    │                    │
                                    ▼                    ▼                    ▼
                           ┌─────────────────┐    ┌──────────────────┐    ┌──────────────────┐
                           │  State:         │    │  State:          │    │  State:          │
                           │  history +=     │    │  history +=      │    │  messages +=     │
                           │  research data  │    │  analysis        │    │  final report    │
                           └─────────────────┘    └──────────────────┘    └──────────────────┘
```

## **Key Benefits of This Multi-Agent Approach**

1. **Specialization**: Each agent focuses on one task (research, analysis, writing)
2. **Modularity**: Easy to add/remove agents or modify individual ones
3. **Traceability**: Full `history` shows exactly what each agent contributed
4. **Scalability**: Can add parallel agents (e.g., multiple researchers) or complex routing
5. **Error Isolation**: If one agent fails, others can still provide partial results

## **Why Use LangGraph?**

- **State Management**: Automatically tracks and passes state between nodes
- **Flexible Routing**: Can create complex workflows (conditional routing, loops)
- **Async Support**: Handles concurrent agent execution
- **Debugging**: Built-in visualization and logging of execution paths

This architecture mimics how human teams work: researchers gather data, analysts interpret it, and writers create polished deliverables. Each agent builds on the previous one's work, creating a comprehensive final product.


