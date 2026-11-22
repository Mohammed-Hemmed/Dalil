# -*- coding: utf-8 -*-
"""
UNIMATE AI Model (ML Fine-tuning-lora pointer / standalone runner)
"""
import os
import sys

# Add root directory to sys.path so it imports the main ai_model
root_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if root_dir not in sys.path:
    sys.path.insert(0, root_dir)

from ai_model import UnimateAI, get_ai_response, PRIMARY_MODEL, FALLBACK_MODEL, API_KEY

if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print(f"==================================================")
    print(f"🎓 UNIMATE AI (Fine-tuning-lora / Gemma-4)")
    print(f"Model: {PRIMARY_MODEL} (Fallback: {FALLBACK_MODEL})")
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
