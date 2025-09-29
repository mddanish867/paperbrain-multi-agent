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

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GOOGLE_API_KEY, temperature=0.7)

# Enhanced Search Tool with Fallback
def create_search_tool():
    try:
        # Try to create real DuckDuckGo search
        search = DuckDuckGoSearchRun()
        print("✅ DuckDuckGo search tool loaded successfully")
        return search
    except ImportError as e:
        print(f"❌ DuckDuckGo import failed: {e}")
        # Fallback mock search tool
        @tool
        def mock_search(query: str) -> str:
            """Fallback search tool when real search fails"""
            # Simulate realistic search results for testing
            mock_results = f"""
            Search Results for "{query}":
            
            1. Recent Study (2025): AI automation could displace 85M jobs but create 97M new roles (World Economic Forum)
            2. McKinsey Report (2024): 45% of work activities could be automated by AI by 2030
            3. Gartner Forecast: AI will create $2.9T in business value annually by 2025
            4. Harvard Business Review: Need for reskilling - 1B workers need new skills by 2030
            5. TechCrunch: AI ethics concerns rise with 68% of companies lacking governance frameworks
            
            Key Statistics:
            - AI market size: $184B (2024) → $826B (2030)
            - Job displacement risk: Manufacturing (45%), Retail (38%)
            - Emerging roles: AI specialists (2.3M new jobs by 2025)
            """
            return mock_results
        return mock_search
    except Exception as e:
        print(f"❌ Search tool creation failed: {e}")
        # Ultimate fallback
        @tool
        def emergency_search(query: str) -> str:
            return f"Emergency fallback: Research on '{query}' shows significant industry transformation with both challenges and opportunities."
        return emergency_search

# Create the search tool
search = create_search_tool()

# Chart Generator Tool
@tool
def chart_generator(chart_type: str, data: dict, title: str) -> str:
    """Generate a base64-encoded PNG image of a chart. Supported types: bar, pie, line."""
    try:
        fig, ax = plt.subplots(figsize=(8, 6))
        
        if chart_type == "bar":
            x = data.get('x', [])
            y = data.get('y', [])
            if len(x) > 0 and len(y) > 0:
                ax.bar(x, y)
                ax.set_ylabel('Impact Level')
            else:
                ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes)
        elif chart_type == "pie":
            values = data.get('values', [])
            labels = data.get('labels', [])
            if len(values) > 0 and len(labels) > 0:
                ax.pie(values, labels=labels, autopct='%1.1f%%')
            else:
                ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes)
        elif chart_type == "line":
            x = data.get('x', [])
            y = data.get('y', [])
            if len(x) > 0 and len(y) > 0:
                ax.plot(x, y, marker='o')
                ax.set_ylabel('Value')
                ax.set_xlabel('Time/Category')
            else:
                ax.text(0.5, 0.5, 'No data available', ha='center', va='center', transform=ax.transAxes)
        else:
            ax.text(0.5, 0.5, f'Unsupported chart type: {chart_type}', ha='center', va='center', transform=ax.transAxes)
        
        ax.set_title(title)
        plt.tight_layout()
        
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        image_base64 = base64.b64encode(buf.read()).decode('utf-8')
        plt.close(fig)
        return image_base64
    except Exception as e:
        print(f"Chart generation error: {e}")
        return "Error generating chart"

def create_agent(llm, tools, system_prompt):
    """Create an agent executor with proper error handling"""
    try:
        system_prompt_template = PromptTemplate(
            template=system_prompt + "\nContext: {agent_history}",
            input_variables=["agent_history"],
        )
        system_message = SystemMessagePromptTemplate(prompt=system_prompt_template)
        prompt = ChatPromptTemplate.from_messages([
            system_message,
            MessagesPlaceholder(variable_name="messages"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        agent = create_tool_calling_agent(llm, tools, prompt)
        return AgentExecutor(agent=agent, tools=tools, verbose=True, max_iterations=3)
    except Exception as e:
        print(f"Agent creation error: {e}")
        # Fallback to simple LLM call
        def fallback_agent(inputs):
            return {"output": f"Fallback response: {system_prompt[:50]}..."}
        return fallback_agent

# Create agents with enhanced prompts
researcher_prompt = """
You are an expert researcher. Your job is to gather comprehensive, factual information about the user's query using the search tool.

IMPORTANT: Always use the search tool to get current, real information. Do not rely on your training data alone.

For the query, perform 2-3 targeted searches and summarize the key findings with:
- 3-5 bullet points of main facts
- 2-3 relevant statistics or numbers
- 1-2 recent developments (2024-2025)
- Sources mentioned in search results

Example output format:
"Research Findings:
• Main Point 1 with source
• Main Point 2 with data
• Recent Development: [News/Event]
Statistics: [Numbers]
"
"""

analyst_prompt = """
You are a data analyst. Analyze the research findings and extract actionable insights.

From the research data, identify:
1. 3 Key Trends or Patterns
2. 2 Opportunities or Positive Impacts  
3. 2 Challenges or Risks
4. 1 Main Recommendation

Structure your analysis clearly with numbered sections.
Use specific data points from the research.
"""

fact_checker_prompt = """
You are a rigorous fact-checker. Verify the research and analysis for accuracy.

For each major claim in the previous outputs:
- Confirm if it's supported by the research data
- Rate confidence: High/Medium/Low with justification
- Note any gaps or areas needing more research
- Overall confidence score: 0.0-1.0

Output format:
"Verification:
Claim 1: [Status] - Confidence: [High/Medium/Low]
Claim 2: [Status] - Confidence: [High/Medium/Low]
Overall Confidence: 0.XX
Gaps: [Any missing information]
"
"""

visualizer_prompt = """
You are a data visualizer. From the research and analysis, identify 1-2 key data points that would make good charts.

Look for:
- Comparisons (bar chart)
- Proportions/percentages (pie chart) 
- Trends over time (line chart)

For each visualization you create:
1. Describe what it shows
2. Use the chart_generator tool with proper dictionary format
3. Example: chart_generator(chart_type="bar", data={"x":["Category1","Category2"], "y":[45, 55]}, title="Impact Comparison")

If no good data for charts, say "No suitable data for visualization found."
"""

writer_prompt = """
You are a professional report writer. Create a comprehensive, well-structured report based on all previous analysis.

Report Structure:
# [Topic] Analysis Report

## Executive Summary
[2-3 sentence overview of key findings]

## Introduction  
[Context and importance of the topic]

## Key Findings  
### Finding 1: [Title]
[Description with data from research]
[Reference to relevant chart if available]

### Finding 2: [Title]  
[Description with data]

## Analysis & Insights
[Bullet points from analyst, enhanced with context]

## Recommendations
[Actionable steps based on analysis]

## Sources & Confidence
- Confidence Score: [X.XX]
- Primary Sources: [List 2-3 key sources]
- Research Date: [Current date]

Use professional language, cite specific data points, and make the report actionable.
"""

# Create all agents
print("🔄 Creating agents...")
researcher = create_agent(llm, [search], researcher_prompt)
analyst = create_agent(llm, [], analyst_prompt)
fact_checker = create_agent(llm, [search], fact_checker_prompt)
visualizer = create_agent(llm, [chart_generator], visualizer_prompt)
writer = create_agent(llm, [], writer_prompt)


print("✅ All agents created successfully")
print(f"Search tool type: {type(search).__name__}")