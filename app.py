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
            "messages":[HumanMessage(content="""
            Analyze the resume for the selected target role.

            Run the full workflow:
            1. Resume analysis
            2. Missing skills analysis
            3. 30 day roadmap generation

            After updating the state, return the final structured resume review
            directly to the user in this exact order:
            1. Resume Score
            2. Resume Summary
            3. Strengths
            4. Missing Skills
            5. 30 Day Roadmap
            6. Projects to Build

            Do not say the state was updated.
            Do not ask what the user wants to see next.
            Do not use placeholders.
            """)],
        },
        config = CONFIG)
        
    place_holder.markdown(final_response['messages'][-1].content)
    
    
chat_input = st.chat_input(placeholder="Follow up questions")
