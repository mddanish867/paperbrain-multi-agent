from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, SystemMessagePromptTemplate
from langchain_core.prompts import PromptTemplate
from langchain_community.tools import DuckDuckGoSearchRun
from .config import GOOGLE_API_KEY
import matplotlib.pyplot as plt
import io
import base64

llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=GOOGLE_API_KEY, temperature=0.7)

# Search Tool
try:
    search = DuckDuckGoSearchRun()
except ImportError:
    @tool
    def mock_research(query: str) -> str:
        """Mock research tool when ddgs is not available"""
        return f"Mock research results for: {query}. This would normally contain real search results."
    search = mock_research()

# New Chart Generator Tool
@tool
def chart_generator(chart_type: str, data: dict, title: str) -> str:
    """Generate a base64-encoded PNG image of a chart. Supported types: bar, pie, line."""
    fig, ax = plt.subplots()
    if chart_type == "bar":
        ax.bar(data.get('x', []), data.get('y', []))
    elif chart_type == "pie":
        ax.pie(data.get('values', []), labels=data.get('labels', []))
    elif chart_type == "line":
        ax.plot(data.get('x', []), data.get('y', []))
    else:
        return "Unsupported chart type."
    ax.set_title(title)
    buf = io.BytesIO()
    fig.savefig(buf, format='png')
    buf.seek(0)
    return base64.b64encode(buf.read()).decode('utf-8')

# Update Visualizer Agent Prompt
visualizer_prompt = """
You are a visualizer. Identify data in the history that can be visualized. Use the chart_generator tool to create relevant charts (bar, pie, line).
Format the data argument as a dictionary. For example:
- Bar chart: {"x": ["Category1", "Category2"], "y": [value1, value2]}
- Pie chart: {"values": [value1, value2], "labels": ["Label1", "Label2"]}
- Line chart: {"x": [x1, x2], "y": [y1, y2]}
Output descriptions like 'Chart 1: Title' and call the tool for each visualization. If no suitable data is found, return 'No data available for visualization.'
"""
def create_agent(llm, tools, system_prompt):
    system_prompt_template = PromptTemplate(
        template=system_prompt + "\nUse the following context if available: {agent_history}",
        input_variables=["agent_history"],
    )
    system_message = SystemMessagePromptTemplate(prompt=system_prompt_template)
    prompt = ChatPromptTemplate.from_messages([
        system_message,
        MessagesPlaceholder(variable_name="messages"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(agent=agent, tools=tools, verbose=True)

# Researcher Agent
researcher_prompt = "You are a researcher. Gather relevant information for the query using search tools."
researcher = create_agent(llm, [search], researcher_prompt)

# Analyst Agent
analyst_prompt = "You are an analyst. Analyze the gathered information and extract key insights."
analyst = create_agent(llm, [], analyst_prompt)

# New Fact Checker Agent
fact_checker_prompt = "You are a fact-checker. Verify claims in the provided history using search tools. Correct inaccuracies, add sources, and estimate a confidence score (0-1) based on source reliability."
fact_checker = create_agent(llm, [search], fact_checker_prompt)

# New Visualizer Agent
visualizer_prompt = "You are a visualizer. Identify data in the history that can be visualized. Use the chart_generator tool to create relevant charts (bar, pie, line). Output descriptions like 'Chart 1: Title' and call the tool for each."
visualizer = create_agent(llm, [chart_generator], visualizer_prompt)

# Writer Agent
writer_prompt = "You are a writer. Compile the analysis into a comprehensive, well-structured report with sections like Introduction, Key Findings, Conclusion. Reference any visuals (e.g., 'See Chart 1') and include sources."
writer = create_agent(llm, [], writer_prompt)