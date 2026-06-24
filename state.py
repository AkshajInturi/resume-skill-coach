from langchain.agents import AgentState
from typing import Annotated
from langgraph.graph.message import add_messages

class ResumeState(AgentState):
    messages: Annotated[list, add_messages]
    resume_text:str
    target_role:str
    resume_summary:str
    resume_score:str
    strengths:list
    missing_skills:list
    roadmap:str