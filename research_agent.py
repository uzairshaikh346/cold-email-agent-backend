import os
import json
import re
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, Runner
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel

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
        return json.loads(cleaned)
    except (json.JSONDecodeError, Exception):
        return default

async def _get_fallback_research(company: str):
    """Generates realistic fallback data if search fails."""
    agent = Agent(
        name="Research Fallback Agent",
        model=OpenAIChatCompletionsModel(model=GROQ_MODEL, openai_client=groq_client),
        instructions="You are a company research simulator. Return ONLY valid JSON."
    )
    prompt = f"""Generate realistic mock research data for: {company}.
      Return ONLY this JSON structure:
      {{
        "company_description": "What the company does in 2 sentences",
        "recent_news": ["News 1", "News 2"],
        "tech_stack": ["tech1", "tech2", "tech3"],
        "pain_points": ["Pain 1", "Pain 2"],
        "company_size": "approximate employee count",
        "is_fallback": true
      }}"""
    result = await Runner.run(agent, prompt)
    
    default_fallback = {
        "company_description": "Unknown company",
        "recent_news": ["No recent news available", "N/A"],
        "tech_stack": ["Unknown", "Unknown", "Unknown"],
        "pain_points": ["Unknown", "Unknown"],
        "company_size": "Unknown",
        "is_fallback": True
    }
    
    return robust_json_parse(result.final_output, default_fallback)

async def run_research_agent(company: str, industry: str):
    """
    Attempts to research a company using Tavily.
    Falls back to LLM simulation if Tavily API key is missing or fails.
    """
    try:
        from tavily import TavilyClient
        print("Tavily imported successfully")
    except ImportError as e:
        print(f"Tavily import failed: {e}")
        return await _get_fallback_research(company)

    tavily_key = os.getenv("TAVILY_API_KEY")
    
    if not tavily_key:
        print("Tavily API key missing, using fallback.")
        return await _get_fallback_research(company)
    
    print(f"Tavily API key starts with: {tavily_key[:5]}***")

    try:
        tavily = TavilyClient(api_key=tavily_key)
        
        # 1. Gather search results
        queries = [
            f"{company} company overview",
            f"{company} recent news 2025",
            f"{company} tech stack engineering"
        ]
        
        results = []
        for q in queries:
            print(f"Running search query: {q}")
            search_result = tavily.search(query=q, max_results=3)
            print(f"Raw Tavily response: {json.dumps(search_result)}")
            results.append(search_result)
        
        # 2. Use LLM to synthesize the results into the required JSON
        agent = Agent(
            name="Research Synthesizer Agent",
            model=OpenAIChatCompletionsModel(model=GROQ_MODEL, openai_client=groq_client),
            instructions="You are a research synthesis expert. Synthesize the provided search results into a clean JSON structure."
        )
        
        results_str = json.dumps(results, indent=2)
        prompt = f"""Synthesize these search results into a company research JSON:
        Search Results: {results_str}
        
        Return ONLY this JSON with no extra text:
        {{
          "company_description": "2 sentence description",
          "recent_news": ["news item 1", "news item 2"],
          "tech_stack": ["tech1", "tech2", "tech3"],
          "pain_points": ["pain1", "pain2"],
          "company_size": "approximate size",
          "is_fallback": false
        }}"""
        
        result = await Runner.run(agent, prompt)
        
        default_fallback = {
            "company_description": "Research failed",
            "recent_news": ["N/A", "N/A"],
            "tech_stack": ["N/A", "N/A", "N/A"],
            "pain_points": ["N/A", "N/A"],
            "company_size": "Unknown",
            "is_fallback": True
        }
        
        return robust_json_parse(result.final_output, default_fallback)
        
    except Exception as e:
        print(f"Research failed for {company} with error: {str(e)}")
        return await _get_fallback_research(company)
