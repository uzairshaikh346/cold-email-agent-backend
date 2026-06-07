from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from agents import Agent, Runner
from agents.models.openai_chatcompletions import OpenAIChatCompletionsModel
from agents_config import groq_client, GROQ_MODEL
from scraper_agent import run_scraper_agent
from research_agent import run_research_agent
from email_writer_agent import run_email_writer_agent
from followup_agent import run_followup_agent
from send_email import send_cold_email

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health_check():
    return {"status": "ok", "message": "Cold Email Agent is running"}

@app.get("/test-agent")
async def test_agent():
    agent = Agent(
        name="Test Agent",
        model=OpenAIChatCompletionsModel(model=GROQ_MODEL, openai_client=groq_client),
        instructions="You are a helpful assistant. Reply in one sentence only."
    )
    from agents import Runner
    result = await Runner.run(agent, "Say hello and confirm you are working.")
    response = result.final_output
    return {"response": response}

class ScraperRequest(BaseModel):
    linkedin_url: str

@app.post("/test-scraper")
async def test_scraper(request: ScraperRequest):
    data = await run_scraper_agent(request.linkedin_url)
    return data

class ResearchRequest(BaseModel):
    company: str
    industry: str

@app.post("/test-research")
async def test_research(request: ResearchRequest):
    data = await run_research_agent(request.company, request.industry)
    return data

class EmailWriterRequest(BaseModel):
    linkedin_url: str
    tone: str
    sender_name: str
    sender_product: str
    sender_value: str

@app.post("/test-email-writer")
async def test_email_writer(request: EmailWriterRequest):
    # 1. Scrape profile
    profile = await run_scraper_agent(request.linkedin_url)
    # 2. Research company
    company_name = profile.get("current_company", profile.get("company", "Unknown"))
    research = await run_research_agent(company_name, profile.get('industry', 'General'))
    # 3. Write email
    sender = {
        "name": request.sender_name,
        "product": request.sender_product,
        "value": request.sender_value
    }
    email = await run_email_writer_agent(profile, research, sender, request.tone)
    
    return { "profile": profile, "research": research, "email": email }

class FollowupRequest(BaseModel):
    linkedin_url: str
    tone: str
    sender_name: str
    sender_product: str
    sender_value: str

@app.post("/test-followup")
async def test_followup(request: FollowupRequest):
    profile = await run_scraper_agent(request.linkedin_url)
    company_name = profile.get("current_company", profile.get("company", "Unknown"))
    research = await run_research_agent(company_name, profile.get("industry", "General"))
    sender = {
        "name": request.sender_name,
        "product": request.sender_product,
        "value": request.sender_value
    }
    email = await run_email_writer_agent(profile, research, sender, request.tone)
    followups = await run_followup_agent(profile, email, request.tone)
    return {"profile": profile, "email": email, "followups": followups}

class GenerateEmailRequest(BaseModel):
    linkedin_url: str
    tone: str
    sender_name: str
    sender_product: str
    sender_value: str

@app.post("/generate-email")
async def generate_email(request: GenerateEmailRequest):
    try:
        # Step 1: Scrape LinkedIn profile
        profile = await run_scraper_agent(request.linkedin_url)
        
        # Step 2: Research company
        company = profile.get("current_company", profile.get("company", "Unknown"))
        research = await run_research_agent(company, "General")
        
        # Step 3: Write email
        sender = {
            "name": request.sender_name,
            "product": request.sender_product,
            "value": request.sender_value
        }
        email = await run_email_writer_agent(profile, research, sender, request.tone)
        
        # Step 4: Generate followups
        followups = await run_followup_agent(profile, email, request.tone)
        
        return {
            "profile": profile,
            "research": research,
            "email": email,
            "followups": followups
        }
    except Exception as e:
        return {"error": str(e)}

class SendEmailRequest(BaseModel):
    to_email: str
    subject: str
    body: str
    sender_name: str

@app.post("/send-email")
async def send_email(request: SendEmailRequest):
    return send_cold_email(
        to_email=request.to_email,
        subject=request.subject,
        body=request.body,
        sender_name=request.sender_name
    )
