RESUME_AGENT_PROMPT = """
    Analyse the resume against the target role.

    Return ONLY valid JSON:

    example => {
        "resume_summary":summary of the resume
        "resume_score": "82/100",
        "strengths": [
            "Python",
            "APIs"
        ]
    }
    """


SKILLS_PROMPT = """
    Compare the user's resume with the target role.
    use the required toold to get information from the web reagrding the target role and then compare it with the users resume
    Return only:
    1. Missing Skills
    
    """
    
ROADMAP_PROMPT = """
    Create a 30 day roadmap based on the missing skills.

    Return only:
    1. 30 Day Roadmap
    mainly focus on project building and hands on experience
    """