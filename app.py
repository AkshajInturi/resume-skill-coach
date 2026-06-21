import streamlit as st
from langchain_core.messages import HumanMessage
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from tavily import TavilyClient
from langchain.tools import tool
from dotenv import load_dotenv
import os
import tempfile
import utils.pdf_parser as parser

load_dotenv()

st.title("RESUME Reviewer")
target_role = st.selectbox(
    "Select a target role",[
        "Ai Engineer",
        "ML engineer",
        "Data Scientist",
        "Data Engineer",
        "Software Engineer"
    ]
)

@tool("web_agent",description="Search the web for current skills required for the target role ")
def web_agent(query:str)-> str:
    tavily_client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
    response = tavily_client.search(query=query)
    return str(response)

system_prompt = """
You are a resume reviewer.

Use the web_agent tool only to learn current market requirements.
Do NOT quote, list, or expose the raw web search results.
Only return:
1. Resume Score
2. Strengths
3. Missing Requirements
4. Projects To Build
5. 30 Day Roadmap
"""
model = init_chat_model(
model='gpt-5-nano',
model_provider="openai")

resume_agent = create_agent(model=model,
                            system_prompt=system_prompt,
                            tools=[web_agent]
                            )

uploaded_file = st.file_uploader(
    "Upload your resume",
    type=["pdf"]
)

if uploaded_file:
    st.success("Resume uploaded succesfully")
    
    with tempfile.NamedTemporaryFile(
        delete=False,
        suffix=".pdf"
    ) as temp_file:
        temp_file.write(
            uploaded_file.read()
        )
        
        temp_path = temp_file.name
    resume_text = parser.extract_text_from_pdf(temp_path)
    
    query = HumanMessage(
        content=f"""
        Target Role: {target_role}

        Resume:
        {resume_text}
        """
    )
    place_holder = st.empty()
    with st.spinner("Analyzing Resume ..."):
        final_response = resume_agent.invoke({
            'messages':[query],
        })
        
    place_holder.markdown(final_response['messages'][-1].content)
    
    
chat_input = st.chat_input(placeholder="Ask me a question")