from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from prompts import ROADMAP_PROMPT

model = init_chat_model(model='gpt-5-nano',
                        model_provider='openai')

road_map_agent = create_agent(
    model=model,
    system_prompt=ROADMAP_PROMPT,
    )
