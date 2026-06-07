import ssl
import certifi
import os
import json
import re
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, Runner
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from tavily import TavilyClient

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
        cleaned = re.sub(r'```(?:json)?', '', cleaned)
        cleaned = cleaned.replace('```', '').strip()
        cleaned = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]', '', cleaned)
        open_braces = cleaned.count('{')
        close_braces = cleaned.count('}')
        if open_braces > close_braces:
            cleaned += '}' * (open_braces - close_braces)
        match = re.search(r'\{.*\}', cleaned, re.DOTALL)
        if match:
            cleaned = match.group(0)
        def replace_newlines(m):
            return m.group(0).replace('\n', '\\n').replace('\r', '\\r')
        cleaned = re.sub(r'"[^"\\]*(?:\\.[^"\\]*)*"', replace_newlines, cleaned, flags=re.DOTALL)
        return json.loads(cleaned)
    except Exception as e:
        print(f"JSON parse error: {e}")
        return default


def extract_name_from_slug(slug: str) -> str:
    """Convert linkedin slug to searchable name"""
    # Remove numbers and special chars, split by hyphens
    slug = re.sub(r'[0-9]+', '', slug)
    parts = slug.replace('-', ' ').strip().split()
    # Capitalize each part
    return ' '.join(p.capitalize() for p in parts if p)


async def run_scraper_agent(linkedin_url: str) -> dict:
    default_fallback = {
        "full_name": "Unknown",
        "headline": "Unknown",
        "current_company": "Unknown",
        "location": "Unknown",
        "about": "N/A",
        "recent_activity": "N/A",
        "skills": [],
        "is_fallback": True
    }

    tavily_key = os.getenv("TAVILY_API_KEY")
    if not tavily_key:
        print("Tavily key missing, using LLM fallback")
        return await _get_fallback_data(linkedin_url, default_fallback)

    try:
        # Extract slug from URL
        # e.g. https://linkedin.com/in/williamhgates/ -> williamhgates
        slug = linkedin_url.rstrip('/').split('/in/')[-1].split('/')[0]
        person_name = extract_name_from_slug(slug)
        print(f"Extracted name from slug '{slug}': '{person_name}'")

        tavily = TavilyClient(api_key=tavily_key)

        # Run targeted searches
        queries = [
            f"{person_name} LinkedIn biography career",
            f"{person_name} professional background company role",
        ]

        all_results = []
        for q in queries:
            print(f"Scraper searching: {q}")
            result = tavily.search(query=q, max_results=3)
            contents = [r.get('content', '') for r in result.get('results', [])]
            all_results.extend(contents)
            print(f"Got {len(contents)} results")

        combined_text = '\n\n'.join(all_results)
        print(f"Total text length: {len(combined_text)}")

        if len(combined_text) < 100:
            print("Not enough data from Tavily, using fallback")
            return await _get_fallback_data(linkedin_url, default_fallback)

        # LLM synthesis
        agent = Agent(
            name="Profile Extractor",
            model=OpenAIChatCompletionsModel(model=GROQ_MODEL, openai_client=groq_client),
            instructions="You are a data extraction expert. Extract person profile from web text. Return ONLY valid JSON, nothing else."
        )

        text_snippet = combined_text[:3000]
        prompt = f"""Extract professional profile information about "{person_name}" from this web content:

{text_snippet}

Return ONLY this JSON (no markdown, no explanation):
{{"full_name": "their actual full name", "headline": "their current job title", "current_company": "company they work at", "location": "city and country", "about": "2-3 sentence professional bio", "recent_activity": "any recent news or activity about them", "skills": ["skill1", "skill2", "skill3"], "is_fallback": false}}"""

        result = await Runner.run(agent, prompt)
        print(f"Scraper LLM raw output: {result.final_output}")

        parsed = robust_json_parse(result.final_output, default_fallback)

        # Validate - if still Unknown, use fallback
        if parsed.get('full_name') in ['Unknown', '', None]:
            print("LLM returned Unknown, using fallback")
            return await _get_fallback_data(linkedin_url, default_fallback)

        return parsed

    except Exception as e:
        print(f"Scraper failed: {e}")
        return await _get_fallback_data(linkedin_url, default_fallback)


async def _get_fallback_data(linkedin_url: str, default: dict) -> dict:
    """LLM-based realistic profile generation"""
    agent = Agent(
        name="Profile Simulator",
        model=OpenAIChatCompletionsModel(model=GROQ_MODEL, openai_client=groq_client),
        instructions="You simulate realistic LinkedIn profiles. Return ONLY valid JSON."
    )

    slug = linkedin_url.rstrip('/').split('/in/')[-1].split('/')[0]
    person_name = extract_name_from_slug(slug)

    prompt = f"""Generate a realistic professional LinkedIn profile for someone whose name is likely "{person_name}" based on their LinkedIn URL: {linkedin_url}

Return ONLY this JSON:
{{"full_name": "realistic full name based on the slug", "headline": "likely job title", "current_company": "likely company", "location": "likely city country", "about": "2-3 sentence realistic bio", "recent_activity": "a plausible recent professional activity", "skills": ["skill1", "skill2", "skill3"], "is_fallback": true}}"""

    result = await Runner.run(agent, prompt)
    print(f"Fallback LLM output: {result.final_output}")

    parsed = robust_json_parse(result.final_output, default)
    parsed['is_fallback'] = True
    return parsed