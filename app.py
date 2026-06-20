from utils.pdf_parser import extract_text_from_pdf as parse_pdf_file
from dotenv import load_dotenv
# Langchain imports 
from langchain.chat_models import init_chat_model
from langchain.tools import tool
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import HumanMessage
from tavily import TavilyClient
import os


load_dotenv()

pdf_file_path = "sample_ai_engineer_resume.pdf"
tavily_client = TavilyClient(api_key= os.getenv("TAVILY_API_KEY"))

target_role = input("enter a target role : ")


@tool("extract_text_from_pdf",description="You will have to extarct the text from the pdf and just return the content")
def extract_text_from_pdf(pdf_file_path: str)-> str:
    return parse_pdf_file(pdf_file_path)

@tool("web_agent",description="Search the web for current skills required for a job role ")
def web_agent(query:str)-> str:
    result = tavily_client.search(query=query)
    return str(result)

agent_prompt = f""" you are a resume skill coaching agent, you will have to summarize the users resume and put it down in points as follows 
1. Resume Score (out of 100)
2. Strengths
3. Missing Skills
4. Top 3 Projects To Build
5. 30 Day Roadmap
    
    these are the final attributes you will have to summarize and also mention them in points strictly and make it in about 100-150 words and remove all escape characters from the generated text
    
    use the web_agent tool when you need current market requirements
    use the extract_text_from_pdf when you nened to extract the text from a resume
     """
     
model = init_chat_model(model='gpt-5-nano',model_provider="openai")
    
pdf_reviewer_agent = create_agent(
    model=model,
    checkpointer=InMemorySaver(),
    tools=[web_agent,extract_text_from_pdf],
    system_prompt=agent_prompt
)

query = HumanMessage(content= f"""
                     Review My resume ,
                     Resume File:{pdf_file_path}
                     Target Role : {target_role}""")
config = {'configurable':{'thread_id':1}}
review_response = pdf_reviewer_agent.invoke(
    {
        "messages":[query]
    },
    config,
)

print(review_response['messages'][-1].content)
