from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

import os
import streamlit as st
from langchain_core.messages import HumanMessage

from agents.supervisor import supervisor_agent
from utils.config_thread import CONFIG

import tempfile
import utils.pdf_parser as parser
import os

load_dotenv()
print("OPENAI_API_KEY =", os.getenv("OPENAI_API_KEY"))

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
    
    place_holder = st.empty()
    with st.spinner("Analyzing Resume ..."):
        final_response = supervisor_agent.invoke({
            "resume_text":resume_text,
            "target_role":target_role,
            "messages":[HumanMessage(content="""Analyze the resume and update the state as required""")],
        },
        config = CONFIG)
        
    place_holder.markdown(final_response['messages'][-1].content)
    
    
chat_input = st.chat_input(placeholder="Follow up questions")