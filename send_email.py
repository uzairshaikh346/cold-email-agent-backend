import resend
import os
from dotenv import load_dotenv

load_dotenv()

resend.api_key = os.getenv("RESEND_API_KEY")

def send_cold_email(
    to_email: str,
    subject: str,
    body: str,
    sender_name: str,
    sender_email: str = "onboarding@resend.dev"
) -> dict:
    try:
        params = {
            "from": f"{sender_name} <{sender_email}>",
            "to": [to_email],
            "subject": subject,
            "text": body,
        }
        email = resend.Emails.send(params)
        return {"success": True, "email_id": email.get("id")}
    except Exception as e:
        return {"success": False, "error": str(e)}
