import ssl
import certifi
import os
import json
import re
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, Runner
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel

load_dotenv()

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

groq_client = AsyncOpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

GROQ_MODEL = "llama-3.1-8b-instant"

def robust_json_parse(text: str, default: dict) -> dict:
    if not text or not text.strip():
        return default
    try:
        cleaned = text.strip()
        cleaned = re.sub(r'```(?:json)?', '', cleaned)
        cleaned = cleaned.replace('```', '').strip()
        cleaned = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', cleaned)
        return json.loads(cleaned)
    except (json.JSONDecodeError, Exception):
        return default

async def run_followup_agent(profile: dict, email: dict, tone: str):
    agent = Agent(
        name="Follow-up Agent",
        model=OpenAIChatCompletionsModel(model=GROQ_MODEL, openai_client=groq_client),
        instructions="You are an expert at writing follow-up email sequences. Write short human follow-up emails. Return ONLY valid JSON with no extra text no markdown no code blocks.",
    )

    name = profile.get("name", profile.get("full_name", "Unknown"))
    role = profile.get("designation", profile.get("headline", "Unknown"))
    company = profile.get("company", profile.get("current_company", "Unknown"))
    subject = email.get("subject", "Following up")

    prompt = f"""Write 3 follow-up emails.
        RECEIVER: {name}, {role} at {company}
        ORIGINAL SUBJECT: {subject}
        TONE: {tone}
        Day 3: Gentle reminder max 80 words. 
        Day 7: Value add max 100 words. 
        Day 14: Breakup email max 60 words.
        Return ONLY this JSON: {{"followups": [
            {{"day": 3, "tag": "Gentle Reminder", "subject": "...", "body": "..."}}, 
            {{"day": 7, "tag": "Value Add", "subject": "...", "body": "..."}}, 
            {{"day": 14, "tag": "Last Attempt", "subject": "...", "body": "..."}}
        ]}}"""

    result = await Runner.run(agent, prompt)
    
    default_fallback = {
        "followups": [
            {"day": 3, "tag": "Gentle Reminder", "subject": "Re: " + email.get("subject", ""), "body": "Just following up on my last email."},
            {"day": 7, "tag": "Value Add", "subject": "Re: " + email.get("subject", ""), "body": "Still interested in discussing how I can help?"},
            {"day": 14, "tag": "Last Attempt", "subject": "Re: " + email.get("subject", ""), "body": "Closing my file on this for now."}
        ]
    }
    
    return robust_json_parse(result.final_output, default_fallback)
