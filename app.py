from dotenv import load_dotenv, find_dotenv
load_dotenv(find_dotenv())

import os
import streamlit as st
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage

from agents.supervisor import supervisor_agent
from utils.config_thread import CONFIG

import tempfile
import utils.pdf_parser as parser
import os

load_dotenv()
print("OPENAI_API_KEY =", os.getenv("OPENAI_API_KEY"))

chat_model = init_chat_model(
    model="gpt-5-nano",
    model_provider="openai"
)

st.title("RESUME Reviewer")
if "resume_state" not in st.session_state:
    st.session_state.resume_state = None

if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

if "analysis_key" not in st.session_state:
    st.session_state.analysis_key = None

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
    current_analysis_key = f"{uploaded_file.name}-{uploaded_file.size}-{target_role}"

    if st.session_state.analysis_key != current_analysis_key:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".pdf"
        ) as temp_file:
            temp_file.write(
                uploaded_file.read()
            )
            
            temp_path = temp_file.name
        resume_text = parser.extract_text_from_pdf(temp_path)
        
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
            
        answer = final_response['messages'][-1].content
        st.session_state.resume_state = final_response
        st.session_state.analysis_key = current_analysis_key
        st.session_state.chat_messages = [
            {
                "role": "assistant",
                "content": answer,
            }
        ]
	    
for message in st.session_state.chat_messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

chat_input = st.chat_input(placeholder="Follow up questions")
if chat_input:
    if st.session_state.resume_state is None:
        st.warning("Pleas update the resume in order to start with your follow up questions ")
    else:
        st.session_state.chat_messages.append({
            "role": "user",
            "content": chat_input,
        })

        with st.chat_message("user"):
            st.markdown(chat_input)

        with st.spinner("Answering..."):
            resume_state = st.session_state.resume_state
            chat_response = chat_model.invoke(
                [
                    SystemMessage(content=f"""
                    You are a resume coach.

                    Use this resume analysis context when relevant:

                    Target role:
                    {resume_state.get("target_role")}

                    Resume score:
                    {resume_state.get("resume_score")}

                    Resume summary:
                    {resume_state.get("resume_summary")}

                    Strengths:
                    {resume_state.get("strengths")}

                    Missing skills:
                    {resume_state.get("missing_skills")}

                    Roadmap:
                    {resume_state.get("roadmap")}

                    If the user asks casual conversation, respond naturally and briefly.
                    If the user asks resume/career questions, answer from the context above.
                    Do not mention internal state.
                    """),
                    HumanMessage(content=chat_input),
                ]
            )
            answer = chat_response.content
            st.session_state.chat_messages.append({
                "role": "assistant",
                "content": answer,
            })

            with st.chat_message("assistant"):
                st.markdown(answer)
