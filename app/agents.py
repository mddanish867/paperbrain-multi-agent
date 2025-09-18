from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.tools import tool
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder, SystemMessagePromptTemplate
from langchain_core.prompts import PromptTemplate
from langchain_community.tools import DuckDuckGoSearchRun
from .config import GOOGLE_API_KEY

llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash", google_api_key=GOOGLE_API_KEY, temperature=0.7)

# Search Tool
search = DuckDuckGoSearchRun()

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
analyst = create_agent(llm, [], analyst_prompt)  # No tools needed

# Writer Agent
writer_prompt = "You are a writer. Compile the analysis into a comprehensive, well-structured report with sections like Introduction, Key Findings, Conclusion."
writer = create_agent(llm, [], writer_prompt)