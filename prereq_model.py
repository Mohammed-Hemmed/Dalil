# -*- coding: utf-8 -*-
"""
UNIMATE Local Prerequisite Timing Classifier
Loads the fine-tuned BERT-tiny model from ML/Fine-tuning-lora.
"""

import json
import os
import subprocess
import sys
import threading
from typing import Dict, Any

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_DIR = os.path.join(BASE_DIR, "ML", "Fine-tuning-lora")
MODEL_DIR = os.environ.get("PREREQ_MODEL_DIR", DEFAULT_MODEL_DIR)
FALLBACK_PYTHON = r"C:\Python314\python.exe"

LABEL_DESCRIPTIONS_AR = {
    "before": "متطلب سابق (يجب اجتيازه قبل تسجيل المادة)",
    "before_or_concurrent": "متطلب سابق أو متزامن (يمكن دراسته قبل المادة أو معها في نفس الفصل)",
    "concurrent": "متطلب متزامن (يُدرس مع المادة في نفس الفصل)",
}

LABEL_DESCRIPTIONS_EN = {
    "before": "Prerequisite (must be completed before taking the course)",
    "before_or_concurrent": "Prerequisite or Concurrent (can be taken before or alongside)",
    "concurrent": "Concurrent (must be taken in the same semester)",
}

_tokenizer = None
_model = None
_torch = None
_use_worker = False
_worker_proc = None
_worker_lock = threading.Lock()


def _load_model():
    global _tokenizer, _model, _torch, _use_worker
    if _use_worker:
        return None, None, None
    if _tokenizer is None or _model is None:
        if not os.path.isdir(MODEL_DIR):
            raise FileNotFoundError(f"Model directory not found: {MODEL_DIR}")
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            _torch = torch
            _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
            _model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
            _model.eval()
        except Exception as exc:
            # If current Python environment lacks compatible torch/transformers (e.g. Python 3.12 with torch 2.3.1),
            # fall back to C:\Python314\python.exe if available.
            if (
                os.path.exists(FALLBACK_PYTHON)
                and os.path.abspath(sys.executable).lower() != os.path.abspath(FALLBACK_PYTHON).lower()
            ):
                _use_worker = True
                return None, None, None
            raise exc
    return _tokenizer, _model, _torch


def _ensure_worker():
    global _worker_proc
    if _worker_proc is None or _worker_proc.poll() is not None:
        worker_code = (
            "import json, sys\n"
            f"sys.path.insert(0, {BASE_DIR!r})\n"
            "import prereq_model\n"
            "for line in sys.stdin:\n"
            "    line = line.strip()\n"
            "    if not line:\n"
            "        continue\n"
            "    try:\n"
            "        req = json.loads(line)\n"
            "        res = prereq_model.predict_prerequisite_timing(req['text'])\n"
            "        print(json.dumps({'ok': True, 'result': res}, ensure_ascii=False), flush=True)\n"
            "    except Exception as e:\n"
            "        print(json.dumps({'ok': False, 'error': str(e)}, ensure_ascii=False), flush=True)\n"
        )
        _worker_proc = subprocess.Popen(
            [FALLBACK_PYTHON, "-u", "-c", worker_code],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
    return _worker_proc


def _predict_via_worker(cleaned: str) -> Dict[str, Any]:
    with _worker_lock:
        proc = _ensure_worker()
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(json.dumps({"text": cleaned}, ensure_ascii=False) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            err = proc.stderr.read() if proc.stderr else "Worker exited unexpectedly"
            raise RuntimeError(f"Fallback Python worker failed: {err}")
        payload = json.loads(line)
        if not payload.get("ok"):
            raise RuntimeError(payload.get("error", "Unknown worker error"))
        return payload["result"]


def predict_prerequisite_timing(text: str) -> Dict[str, Any]:
    """Predict prerequisite timing ('before', 'before_or_concurrent', 'concurrent')."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Input text cannot be empty")

    tokenizer, model, torch = _load_model()
    if _use_worker:
        return _predict_via_worker(cleaned)

    inputs = tokenizer(
        cleaned,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )

    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0]

    id2label = model.config.id2label
    probabilities: Dict[str, float] = {}
    best_idx = int(torch.argmax(probs).item())

    for idx, prob in enumerate(probs.tolist()):
        label = id2label.get(idx) or id2label.get(str(idx)) or str(idx)
        probabilities[label] = round(prob * 100, 2)

    best_label = id2label.get(best_idx) or id2label.get(str(best_idx)) or str(best_idx)
    confidence = probabilities[best_label]

    return {
        "input": cleaned,
        "label": best_label,
        "label_ar": LABEL_DESCRIPTIONS_AR.get(best_label, best_label),
        "label_en": LABEL_DESCRIPTIONS_EN.get(best_label, best_label),
        "confidence": confidence,
        "probabilities": probabilities,
    }
