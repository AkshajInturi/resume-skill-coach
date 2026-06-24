from langchain_core.messages import HumanMessage,ToolMessage
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool,ToolRuntime
from agents.resume_agent import resume_agent
from agents.skills_agent import skills_agent
from agents.roadmap_agent import road_map_agent
from langgraph.types import Command
import json
from state import ResumeState
from utils.config_thread import CONFIG

model = init_chat_model(model='gpt-5-nano',
                        model_provider='openai')

@tool
def run_resume_agent(runtime:ToolRuntime):
    """Call the resume_agent and update the state as required"""
    resume_text = runtime.state['resume_text']
    target_role = runtime.state['target_role']
    
    response = resume_agent.invoke(
        {'messages':
            [HumanMessage(
                content=f"""
                Resume :{resume_text}
                Target ROle:{target_role}""")]},
    )
    result = json.loads(
        response['messages'][-1].content
    )
    
    return Command(
        update={
            "resume_summary": result["resume_summary"],
            "resume_score": result["resume_score"],
            "strengths": result["strengths"],
            "messages": [
                ToolMessage(
                    content="Successfully completed resume analysis.",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )
    
@tool
def run_skills_agent(runtime: ToolRuntime):
    """Compare the users resume with the target role and return the missing skills"""
    resume_text = runtime.state['resume_text']
    resume_summary = runtime.state['resume_summary']
    target_role = runtime.state['target_role']
    
    response = skills_agent.invoke(
        {'messages':[HumanMessage(
            content=f"""
            Resume Summary : {resume_summary}
            resume text : {resume_text}
            target role : {target_role}"""
        )]},
    )
    

    return Command(
        update={
            "missing_skills": response["messages"][-1].content,
            "messages": [
                ToolMessage(
                    content="Successfully completed missing skills analysis.",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )

    
@tool
def run_road_map_agent(runtime: ToolRuntime):
    """Call the roadmap agent and update the state with the generated roadmap."""
    resume_text = runtime.state['resume_text']
    resume_summary = runtime.state['resume_summary']
    target_role = runtime.state['target_role']
    missing_skills = runtime.state['missing_skills']
    
    response = road_map_agent.invoke(
        {
            'messages':[HumanMessage(
                content=f"""
                    Resume Summary : {resume_summary}
                    resume text : {resume_text}
                    target role : {target_role}
                    missing skills : {missing_skills}
                """
            )]
        },
    )
    
    return Command(
        update={
            "roadmap": response["messages"][-1].content,
            "messages": [
                ToolMessage(
                    content="Successfully generated roadmap.",
                    tool_call_id=runtime.tool_call_id,
                )
            ],
        }
    )


supervisor_agent = create_agent(
    model=model,
    tools=[run_resume_agent,run_road_map_agent,run_skills_agent],
    state_schema=ResumeState,
    system_prompt="""
    You are a resume review supervisor.

    Workflow:
    1. First call run_resume_agent.
    2. Then call run_skills_agent.
    3. Then call run_road_map_agent.

    After all tools finish, produce the final answer using ONLY the values
    stored in state:
    - resume_score
    - resume_summary
    - strengths
    - missing_skills
    - roadmap

    Do not say "if available".
    Do not use placeholders.
    Do not ask the user whether they want details.
    Do not summarize what you did.

    Format the final answer exactly like this:

    ## Resume Review

    ### Resume Score
    <resume_score>

    ### Resume Summary
    <resume_summary>

    ### Strengths
    - <strength 1>
    - <strength 2>

    ### Missing Skills
    <missing_skills>

    ### 30 Day Roadmap
    <roadmap>

    ### Projects to Build
    Extract concrete project ideas from the roadmap. If the roadmap already
    includes projects, list them. Otherwise suggest 2-3 projects based only on
    the missing skills and target role.
    """
)
    
