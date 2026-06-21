import streamlit as st
from langchain_core.messages import HumanMessage
from langchain.chat_models import init_chat_model
from langchain.agents import create_agent
from tavily import TavilyClient
from langgraph.checkpoint.memory import InMemorySaver
from langchain.tools import tool
from dotenv import load_dotenv
import os
import tempfile
import utils.pdf_parser as parser

load_dotenv()

config = {'configurable':{'thread_id':1}}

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
    
    model = init_chat_model(
    model='gpt-5-nano',
    model_provider="openai")
    
    # Code if you do not want to stream it
    # model_resp = model.invoke(f"""Summarize the resume text : {resume_text} and compare it with hwo well it does againt the target role : {target_role} 
    #                           You must return the following parameters back
    #                           1.Resume score : score/100
    #                           2.Strengths
    #                           3.Missing Skills""")
    
    model_prompt = f"""Summarize the resume text : {resume_text} and compare it with hwo well it does againt the target role : {target_role} 
                              You must return the following parameters back
                              1.Resume score : score/100
                              2.Strengths
                              3.Missing Skills"""
    
    placeholder = st.empty()
    full_response = ""
    for chunk in model.stream(model_prompt):
        if chunk.content:
            full_response+=chunk.content
            placeholder.markdown(full_response)