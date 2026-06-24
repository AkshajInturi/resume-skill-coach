from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from prompts import RESUME_AGENT_PROMPT

model = init_chat_model(model='gpt-5-nano',
                        model_provider='openai')
    
    
resume_agent = create_agent(
        model=model,
        system_prompt=RESUME_AGENT_PROMPT,
    )
