# -*- coding: utf-8 -*-
"""
UNIMATE Local Prerequisite Timing Classifier
Loads the fine-tuned BERT-tiny model from ML/Fine-tuning-lora.
"""

import os
from typing import Dict, Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_DIR = os.path.join(BASE_DIR, "ML", "Fine-tuning-lora")
MODEL_DIR = os.environ.get("PREREQ_MODEL_DIR", DEFAULT_MODEL_DIR)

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


def _load_model():
    global _tokenizer, _model
    if _tokenizer is None or _model is None:
        if not os.path.isdir(MODEL_DIR):
            raise FileNotFoundError(f"Model directory not found: {MODEL_DIR}")
        _tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
        _model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
        _model.eval()
    return _tokenizer, _model


def predict_prerequisite_timing(text: str) -> Dict[str, Any]:
    """Predict prerequisite timing ('before', 'before_or_concurrent', 'concurrent')."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Input text cannot be empty")

    tokenizer, model = _load_model()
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
