from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from tavily import TavilyClient
import os
from prompts import SKILLS_PROMPT

model = init_chat_model(model='gpt-5-nano',
                        model_provider='openai')

@tool("skills_web_search",description="""Search the web for required information """)
def skills_web_search(query):
    tavily_client = TavilyClient(api_key=os.getenv("TAVILLY_API_KEY"))
    return tavily_client.search(query)

skills_agent = create_agent(
    model=model,
    tools=[skills_web_search],
    system_prompt=SKILLS_PROMPT,
)
