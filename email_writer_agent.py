import ssl
import certifi
import os
import json
import re
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, Runner
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

load_dotenv()

groq_client = AsyncOpenAI(
    api_key=os.getenv("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1"
)

GROQ_MODEL = "llama-3.1-8b-instant"

def robust_json_parse(text: str, default: dict) -> dict:
    if not text or not text.strip():
        return default
    try:
        cleaned = text.strip()
        # Remove markdown code blocks
        cleaned = re.sub(r'```(?:json)?', '', cleaned)
        cleaned = cleaned.replace('```', '').strip()
        # Remove control characters
        cleaned = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', cleaned)
        
        # Fix missing closing brace
        open_braces = cleaned.count('{')
        close_braces = cleaned.count('}')
        if open_braces > close_braces:
            cleaned += '}' * (open_braces - close_braces)
        
        # Extract JSON object if there's extra text around it
        match = re.search(r'\{.*\}', cleaned, re.DOTALL)
        if match:
            cleaned = match.group(0)
        
        # Fix literal newlines inside JSON string values
        def replace_newlines_in_strings(m):
            return m.group(0).replace('\n', '\\n').replace('\r', '\\r')
        cleaned = re.sub(r'"[^"\\]*(?:\\.[^"\\]*)*"', replace_newlines_in_strings, cleaned, flags=re.DOTALL)
        
        return json.loads(cleaned)
    except (json.JSONDecodeError, Exception) as e:
        print(f"JSON parse error: {e}")
        return default

async def run_email_writer_agent(profile: dict, research: dict, sender: dict, tone: str):
    agent = Agent(
        name="Email Writer Agent",
        model=OpenAIChatCompletionsModel(model=GROQ_MODEL, openai_client=groq_client),
        instructions="Return ONLY a JSON object with exactly two keys: subject and body. No markdown, no code blocks, no explanation. Always close the JSON with }."
    )
    
    name = profile.get('name', profile.get('full_name', 'Unknown'))
    designation = profile.get('designation', profile.get('headline', 'Unknown'))
    company = profile.get('company', profile.get('current_company', 'Unknown'))
    skills = profile.get('skills', [])
    activity = profile.get('recentActivity', profile.get('recent_activity', 'None'))
    bio = profile.get('bio', profile.get('about', 'None'))
    desc = research.get('company_description', research.get('companyDesc', 'Unknown'))
    news = research.get('recent_news', research.get('recentNews', []))
    stack = research.get('tech_stack', research.get('techStack', []))
    pain = research.get('pain_points', research.get('painPoints', 'Unknown'))
    sname = sender['name']
    product = sender['product']
    value = sender['value']

    prompt = f"""Write a cold email using this data:

RECEIVER PROFILE:
- Name: {name}
- Role: {designation} at {company}
- Skills: {skills}
- Recent Activity: {activity}
- Bio: {bio}

COMPANY RESEARCH:
- Company: {desc}
- Recent News: {news}
- Tech Stack: {stack}
- Pain Point: {pain}

SENDER INFO:
- Name: {sname}
- Product: {product}
- Value: {value}

TONE: {tone} (formal=professional, friendly=warm, startup=bold and energetic)

STRICT RULES:
1. Include AT LEAST 3 specific personal details from the profile
2. NEVER use 'I hope this email finds you well'
3. Reference their recent activity or tech stack
4. Keep it under 150 words
5. Sound human, not robotic

Return ONLY valid JSON on a single line like this example:
{{"subject": "Your subject here", "body": "Hi Name,\\n\\nEmail body here.\\n\\nBest,\\n{sname}"}}"""
      
    print("Email writer prompt sent")
    result = await Runner.run(agent, prompt)
    print(f"Raw email output: {result.final_output}")
    
    default_fallback = {
        "subject": "Reaching out",
        "body": "Hi there, I am reaching out to discuss how we can help you."
    }
    
    parsed = robust_json_parse(result.final_output, default_fallback)
    print(f"Parsed email: {parsed}")
    
    return parsed