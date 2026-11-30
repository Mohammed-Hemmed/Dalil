# -*- coding: utf-8 -*-
"""
UNIMATE AI Model Engine
Connects the web platform (server.py) to Alibaba Cloud Model Studio (Qwen VL OCR).
"""

import json
import os
import sys
import urllib.error
import urllib.request
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# Configuration
DEFAULT_API_KEY = "sk-ws-H.DIYRIMM.hsTV.MEUCIQDSvgzuWrx5RqoOA19XmaKdD4fDYFgsE3cAxZ8bB0RFCQIgFmIXp39dsJPCIAbg8-qP5_TQnyw_P09HiY7mPx22ec0"
DEFAULT_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"

API_KEY = os.environ.get("DASHSCOPE_API_KEY", DEFAULT_API_KEY).strip()
BASE_URL = os.environ.get("DASHSCOPE_BASE_URL", DEFAULT_BASE_URL).strip().rstrip("/")
PRIMARY_MODEL = os.environ.get("AI_MODEL", "qwen-vl-ocr").strip()
FALLBACK_MODEL = os.environ.get("FALLBACK_MODEL", "qwen-vl-plus").strip()


def _call_chat_completions(model: str, system_instruction: str, prompt: str, timeout: int = 60) -> str:
    url = f"{BASE_URL}/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.7,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    choices = data.get("choices") or []
    if choices:
        content = (choices[0].get("message") or {}).get("content")
        if content:
            return content.strip()
    return ""


class UnimateAI:
    def __init__(self, model_name: str = PRIMARY_MODEL):
        self.model_name = model_name

    def predict(self, prompt: str, major: str = "عام", language: str = "ar") -> str:
        if not API_KEY:
            return (
                "⚠️ لم يتم الاتصال بموديل الذكاء الاصطناعي بنجاح. "
                "يرجى التأكد من صحة مفتاح API."
            )

        system_instruction = (
            f"You are UNIMATE, a smart, friendly, and highly knowledgeable university academic assistant. "
            f"The student's major or field of interest is: '{major}'. "
            f"Respond clearly, accurately, and helpfully using clean Markdown formatting. "
            f"Language to use: {'Arabic' if language == 'ar' else 'English'} (or the language the user writes in). "
            f"Include relevant academic advice, formulas, or step-by-step solutions when appropriate."
        )

        # Try primary model first (e.g. qwen-vl-ocr)
        try:
            text = _call_chat_completions(self.model_name, system_instruction, prompt)
            if text:
                return text
        except urllib.error.HTTPError as err:
            err_body = err.read().decode("utf-8", errors="replace")
            err_msg = f"HTTP {err.code}: {err_body}"
            print(f"[UNIMATE AI] Primary model '{self.model_name}' encountered an error: {err_msg}")
            if FALLBACK_MODEL and FALLBACK_MODEL != self.model_name:
                try:
                    print(f"[UNIMATE AI] Falling back to backup model '{FALLBACK_MODEL}'...")
                    text = _call_chat_completions(FALLBACK_MODEL, system_instruction, prompt)
                    if text:
                        return text
                except Exception as fallback_err:
                    print(f"[UNIMATE AI] Fallback model '{FALLBACK_MODEL}' also failed: {fallback_err}")
            return f"⚠️ حدث خطأ أثناء الاتصال بالموديل: {err_msg}"
        except Exception as err:
            err_msg = str(err)
            print(f"[UNIMATE AI] Primary model '{self.model_name}' encountered an error: {err_msg}")
            if FALLBACK_MODEL and FALLBACK_MODEL != self.model_name:
                try:
                    print(f"[UNIMATE AI] Falling back to backup model '{FALLBACK_MODEL}'...")
                    text = _call_chat_completions(FALLBACK_MODEL, system_instruction, prompt)
                    if text:
                        return text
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
