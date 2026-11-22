# -*- coding: utf-8 -*-
"""
UNIMATE AI Model Engine
Connects the web platform (server.py) to Google GenAI (Gemma / Gemini).
"""

import os
import sys
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


# Configuration
DEFAULT_API_KEY = "AQ.Ab8RN6KbfwFm-uD7CtoBiAgfVhR1X4XfK3AuPkNkdOCisgQLKQ"
API_KEY = os.environ.get("GEMINI_API_KEY", DEFAULT_API_KEY).strip()
PRIMARY_MODEL = os.environ.get("AI_MODEL", "gemma-4-26b-a4b-it").strip()
FALLBACK_MODEL = os.environ.get("FALLBACK_MODEL", "gemini-3.5-flash").strip()

# Lazy client initialization
_client = None

def get_client():
    global _client
    if _client is None:
        try:
            from google import genai
            _client = genai.Client(api_key=API_KEY)
        except Exception as e:
            print(f"[UNIMATE AI] Warning: Could not initialize Google GenAI Client: {e}")
            _client = None
    return _client

class UnimateAI:
    def __init__(self, model_name: str = PRIMARY_MODEL):
        self.model_name = model_name

    def predict(self, prompt: str, major: str = "عام", language: str = "ar") -> str:
        client = get_client()
        if not client:
            return (
                "⚠️ لم يتم الاتصال بموديل الذكاء الاصطناعي بنجاح. "
                "يرجى التأكد من تثبيت مكتبة `google-genai` وصحة مفتاح API."
            )

        system_instruction = (
            f"You are UNIMATE, a smart, friendly, and highly knowledgeable university academic assistant. "
            f"The student's major or field of interest is: '{major}'. "
            f"Respond clearly, accurately, and helpfully using clean Markdown formatting. "
            f"Language to use: {'Arabic' if language == 'ar' else 'English'} (or the language the user writes in). "
            f"Include relevant academic advice, formulas, or step-by-step solutions when appropriate."
        )

        from google.genai import types
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.7,
        )

        # Try primary model first (e.g. gemma-4-26b-a4b-it)
        try:
            response = client.models.generate_content(
                model=self.model_name,
                contents=prompt,
                config=config,
            )
            if response and response.text:
                return response.text.strip()
        except Exception as err:
            err_msg = str(err)
            print(f"[UNIMATE AI] Primary model '{self.model_name}' encountered an error: {err_msg}")
            
            # If primary model is unavailable or overloaded (503 / 404), fallback smoothly
            if FALLBACK_MODEL and FALLBACK_MODEL != self.model_name:
                try:
                    print(f"[UNIMATE AI] Falling back to backup model '{FALLBACK_MODEL}'...")
                    response = client.models.generate_content(
                        model=FALLBACK_MODEL,
                        contents=prompt,
                        config=config,
                    )
                    if response and response.text:
                        return response.text.strip()
                except Exception as fallback_err:
                    print(f"[UNIMATE AI] Fallback model '{FALLBACK_MODEL}' also failed: {fallback_err}")
            
            return f"⚠️ حدث خطأ أثناء الاتصال بالموديل: {err_msg}"

        return "لم يتم استلام رد من الموديل."

# Global helper function called by server.py:
# server.py calls: ai_model.get_ai_response(prompt=query, major=data.major, language=data.language)
_engine = UnimateAI()

def get_ai_response(prompt: str, major: str = "عام", language: str = "ar") -> str:
    return _engine.predict(prompt=prompt, major=major, language=language)

# CLI Testing mode (run: python ai_model.py)
if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print(f"==================================================")
    print(f"🎓 UNIMATE AI Terminal Test")
    print(f"Model: {PRIMARY_MODEL} (Fallback: {FALLBACK_MODEL})")
    print(f"API Key: {'[Configured]' if API_KEY else '[Missing]'}")
    print(f"Write your prompt or 'exit' to quit.")
    print(f"==================================================\n")

    while True:
        try:
            msg = input("أنت: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg or msg.lower() in ("exit", "quit"):
            break
        print("\nUNIMATE يفكر...", end="\r", flush=True)
        reply = get_ai_response(msg)
        print(f"UNIMATE:\n{reply}\n")
