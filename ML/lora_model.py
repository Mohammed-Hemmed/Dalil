import os
import sys
from google import genai
from google.genai import types

# غيّر الموديل من هنا
MODEL = "gemma-4-26b-a4b-it"

API_KEY = os.environ.get("GEMINI_API_KEY", "AQ.Ab8RN6KbfwFm-uD7CtoBiAgfVhR1X4XfK3AuPkNkdOCisgQLKQ")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

client = genai.Client(api_key=API_KEY)
chat = client.chats.create(
    model=MODEL,
    config=types.GenerateContentConfig(
        system_instruction="You are a helpful assistant. Reply in the language the user writes in."
    ),
)

print(f"شات بوت ({MODEL}) - اكتب exit للخروج\n")
while True:
    msg = input("أنت: ").strip()
    if msg.lower() == "exit":
        break
    if not msg:
        continue
    try:
        print("البوت: ", end="", flush=True)
        for chunk in chat.send_message_stream(msg):
            print(chunk.text or "", end="", flush=True)
        print("\n")
    except Exception as e:
        print(f"\n[خطأ] {e}\n")
