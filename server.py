"""
UNIMATE - Smart University Assistant Backend (FastAPI)
Modularized: auth.py for JWT/Bcrypt, database.py for SQL (SQLite or Postgres), ai_model.py for AI.
"""

import csv
import os
import re
import sys
from pathlib import Path
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException, Header, Depends, UploadFile, File, Body, Form
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

# -----------------------------------------------------------------
# Ensure current directory is in sys.path
# -----------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# -----------------------------------------------------------------
# Local modules (with resilient fallbacks)
# -----------------------------------------------------------------
try:
    import database
except ImportError:
    from . import database

try:
    import ai_model
    print("[UNIMATE] Successfully loaded AI model from ai_model.py")
except Exception as err:
    print(f"[UNIMATE WARNING] Failed to import ai_model: {err}")
    class MockUnimateAI:
        def predict(self, prompt: str, major: str = "عام", language: str = "ar") -> str:
            return (
                f"### 🎓 مرحباً بك في UNIMATE ({major})\n\n"
                f"تم استلام استفسارك: **{prompt}**\n\n"
                f"> *تنبيه:* تعذر تشغيل الموديل، السبب: `{err}`"
            )
    class MockAIModule:
        UnimateAI = MockUnimateAI
        @staticmethod
        def get_ai_response(prompt: str, major: str = "عام", language: str = "ar") -> str:
            return MockUnimateAI().predict(prompt, major, language)
    ai_model = MockAIModule()

try:
    from auth import create_access_token, decode_access_token, get_password_hash, verify_password
except ImportError:
    from .auth import create_access_token, decode_access_token, get_password_hash, verify_password

from assistant import IntegratedAssistant
from ocr_pipeline import IMAGE_EXTENSIONS, PDF_EXTENSIONS, OCRError
from rag_system import RAGError, TEXT_EXTENSIONS

# -----------------------------------------------------------------
# Integrated OCR + RAG + Context Memory + Stateless Qwen Assistant
# -----------------------------------------------------------------
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

_assistant_instance: Optional[IntegratedAssistant] = None


def get_integrated_assistant() -> IntegratedAssistant:
    global _assistant_instance
    if _assistant_instance is not None:
        return _assistant_instance

    api_key = (
        os.environ.get("QWEN_API_KEY")
        or os.environ.get("DASHSCOPE_API_KEY")
        or getattr(ai_model, "API_KEY", "")
    ).strip()
    base_url = (
        os.environ.get("QWEN_BASE_URL")
        or os.environ.get("DASHSCOPE_BASE_URL")
        or getattr(ai_model, "BASE_URL", "https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
    ).strip()
    chat_model = (
        os.environ.get("QWEN_MODEL")
        or os.environ.get("CHAT_MODEL")
        or "qwen-plus"
    ).strip()
    fallback_model = (
        os.environ.get("FALLBACK_MODEL")
        or os.environ.get("AI_MODEL")
        or "qwen-vl-plus"
    ).strip()

    _assistant_instance = IntegratedAssistant.from_env(
        persist_dir=os.environ.get("RAG_PERSIST_DIR") or os.path.join(BASE_DIR, "rag_store"),
        session_dir=os.environ.get("SESSION_STORAGE_DIR") or os.path.join(BASE_DIR, "sessions"),
        api_key=api_key,
        base_url=base_url,
        model=chat_model,
        fallback_model=fallback_model,
    )
    return _assistant_instance

# Prerequisite classifier is embedded directly below (no external prereq_model import needed)

# -----------------------------------------------------------------
# FastAPI app configuration
# -----------------------------------------------------------------
app = FastAPI(
    title="UNIMATE API",
    description="Smart University Assistant Backend with SQL Auth & Python AI Engine",
    version="2.0.0",
)

# Enable CORS for any origin (adjust in production if needed)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static assets (frontend)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")

# -----------------------------------------------------------------
# Security – JWT via HTTP Bearer
# -----------------------------------------------------------------
security = HTTPBearer()
optional_security = HTTPBearer(auto_error=False)

def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> Dict[str, Any]:
    token = credentials.credentials
    payload = decode_access_token(token)
    if not payload or "sub" not in payload:
        raise HTTPException(status_code=401, detail="رمز الدخول غير صالح أو منتهي")
    user = database.get_user_by_id(payload["sub"])
    if not user:
        raise HTTPException(status_code=401, detail="المستخدم غير موجود")
    return user


def get_optional_user(credentials: Optional[HTTPAuthorizationCredentials] = Depends(optional_security)) -> Optional[Dict[str, Any]]:
    if not credentials or not credentials.credentials:
        return None
    try:
        payload = decode_access_token(credentials.credentials)
        if not payload or "sub" not in payload:
            return None
        return database.get_user_by_id(payload["sub"])
    except Exception:
        return None

# -----------------------------------------------------------------
# Request models
# -----------------------------------------------------------------
class RegisterRequest(BaseModel):
    student_id: str
    full_name: str
    password: str
    major: Optional[str] = "الذكاء الاصطناعي"
    email: Optional[str] = None

class LoginRequest(BaseModel):
    student_id: str
    password: str

class UpdateMajorRequest(BaseModel):
    major: str

class ChatRequest(BaseModel):
    message: str
    history: Optional[List[Dict[str, Any]]] = []
    major: Optional[str] = "علوم الحاسب وتقنية المعلومات"
    language: Optional[str] = "ar"
    session_id: Optional[str] = "default"
    use_rag: Optional[bool] = True
    top_k: Optional[int] = 5
    source_filter: Optional[str] = None

class RagQueryRequest(BaseModel):
    query: str
    top_k: int = 5
    min_score: Optional[float] = None
    modality_filter: Optional[str] = None

class RagIngestTextRequest(BaseModel):
    text: str
    source: Optional[str] = "manual_input.txt"
    modality: Optional[str] = "text_document"

class SessionResetRequest(BaseModel):
    session_id: str = "default"

class GpaCourse(BaseModel):
    name: Optional[str] = "مادة"
    credits: float
    grade: str

class GpaRequest(BaseModel):
    scale: float = 5.0
    previous_gpa: Optional[float] = 0.0
    previous_credits: Optional[float] = 0.0
    courses: List[GpaCourse]

class PrereqRequest(BaseModel):
    text: Optional[str] = ""
    source_course: Optional[str] = ""
    target_course: Optional[str] = ""

# -----------------------------------------------------------------
# Authentication endpoints (JWT based)
# -----------------------------------------------------------------
@app.post("/api/auth/register")
async def register(data: RegisterRequest):
    student_id = (data.student_id or "").strip()
    full_name = re.sub(r"\s+", " ", (data.full_name or "").strip())
    password = (data.password or "").strip()
    major = (data.major or "الذكاء الاصطناعي").strip()

    if not student_id or not password or not full_name:
        raise HTTPException(status_code=400, detail="يرجى ملء جميع الحقول المطلوبة")
    if not re.fullmatch(r"\d{7}", student_id):
        raise HTTPException(status_code=400, detail="الرقم الجامعي يجب أن يتكون من 7 أرقام فقط")
    if len(full_name) > 30:
        raise HTTPException(status_code=400, detail="الاسم الثلاثي يجب ألا يتجاوز 30 حرفاً")
    if not re.fullmatch(r"[\u0621-\u064A\u0671-\u06D3a-zA-Z\s]+", full_name):
        raise HTTPException(status_code=400, detail="الاسم يجب أن يحتوي على حروف فقط بدون أرقام أو رموز")
    name_parts = full_name.split(" ")
    if len(name_parts) != 3:
        raise HTTPException(status_code=400, detail="يرجى إدخال الاسم الثلاثي (الاسم الأول واسم الأب واسم العائلة)")
    if major != "الذكاء الاصطناعي":
        raise HTTPException(status_code=400, detail="التخصص المتاح حالياً هو الذكاء الاصطناعي فقط")
    if len(password) < 4:
        raise HTTPException(status_code=400, detail="كلمة المرور يجب أن تكون 4 أحرف أو أرقام على الأقل")

    fname, sname, lname = name_parts[0], name_parts[1], name_parts[2]
    try:
        user_info = database.register_user(
            student_id=student_id,
            fname=fname,
            sname=sname,
            lname=lname,
            password=password,
            major=major,
            email=data.email.strip() if data.email else None,
        )
        access_token = create_access_token({"sub": user_info["user_id"], "student_id": student_id, "username": student_id})
        return {
            "success": True,
            "message": "تم إنشاء الحساب بنجاح",
            "token": access_token,
            "user": {
                "id": user_info["user_id"],
                "student_id": student_id,
                "username": student_id,
                "Fname": fname,
                "Sname": sname,
                "Lname": lname,
                "full_name": user_info["full_name"],
                "major": user_info["major"],
                "email": user_info["email"],
            },
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"خطأ في قاعدة البيانات: {str(e)}")

@app.post("/api/auth/login")
async def login(data: LoginRequest):
    student_id = (data.student_id or "").strip()
    password = (data.password or "").strip()
    if not re.fullmatch(r"\d{7}", student_id):
        raise HTTPException(status_code=400, detail="الرقم الجامعي يجب أن يتكون من 7 أرقام فقط")
    user = database.login_user(student_id, password)
    if not user:
        raise HTTPException(status_code=401, detail="الرقم الجامعي أو كلمة المرور غير صحيحة")
    token = create_access_token({"sub": user["id"], "student_id": user["student_id"], "username": user.get("username", user["student_id"])})
    return {
        "success": True,
        "message": "تم تسجيل الدخول بنجاح",
        "token": token,
        "user": user,
    }

@app.get("/api/auth/me")
async def get_me(current_user: Dict[str, Any] = Depends(get_current_user)):
    return {"user": current_user}

@app.post("/api/auth/update-major")
async def update_major(
    data: UpdateMajorRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    database.update_user_major(current_user["id"], data.major.strip())
    return {"success": True, "message": "تم تحديث التخصص بنجاح", "major": data.major}

@app.post("/api/auth/logout")
async def logout():
    # JWT is stateless – client simply discards token.
    return {"success": True, "message": "تم تسجيل الخروج بنجاح"}

# -----------------------------------------------------------------
# AI Chat endpoint (Integrated OCR + RAG + Context Memory + Qwen)
# -----------------------------------------------------------------
def _build_student_plan_context(user: Optional[Dict[str, Any]], language: str) -> str:
    """Builds a structured summary of the study plan and the student's passed/available/locked courses."""
    courses = _load_study_plan_courses()
    if not courses:
        return ""

    use_en = (language or "ar").lower() == "en"
    total_credits = sum(c["credit"] for c in courses)

    if not user:
        lines = [
            "Official Study Plan Overview (guest user, no passed courses recorded yet):",
            f"Total courses: {len(courses)}, Total credits: {total_credits}",
        ]
        for c in courses:
            name = c["name_en"] if use_en else c["name_ar"]
            prereq_str = ", ".join(c["prerequisites"]) if c["prerequisites"] else "None"
            lines.append(f"- [L{c['level']}] {c['course_id']} | {name} ({c['credit']} cr) | Prereqs: {prereq_str}")
        return "\n".join(lines)

    passed_ids = set(database.get_user_passed_courses(user["id"]))
    passed_list = []
    available_list = []
    locked_list = []
    passed_credits = 0

    for c in courses:
        cid = c["course_id"]
        name = c["name_en"] if use_en else c["name_ar"]
        prereqs = c.get("prerequisites") or []
        if cid in passed_ids:
            passed_credits += c["credit"]
            passed_list.append(f"[L{c['level']}] {cid} ({name}, {c['credit']} cr)")
        else:
            missing = [p for p in prereqs if p not in passed_ids]
            if not missing:
                available_list.append(f"[L{c['level']}] {cid} ({name}, {c['credit']} cr)")
            else:
                locked_list.append(f"[L{c['level']}] {cid} ({name}, {c['credit']} cr) — missing: {', '.join(missing)}")

    lines = [
        f"Logged-in Student: {user.get('full_name', '')} (ID: {user.get('student_id', '')}, Major: {user.get('major', '')})",
        f"Study Plan Progress: {len(passed_list)}/{len(courses)} courses passed ({passed_credits}/{total_credits} credits).",
        "Passed courses: " + ("; ".join(passed_list) if passed_list else "None yet"),
        "Available courses (prerequisites satisfied, ready to register): " + ("; ".join(available_list) if available_list else "None"),
        "Locked courses (missing prerequisites): " + ("; ".join(locked_list) if locked_list else "None"),
        "Use this exact student progress when advising on course registration, remaining courses, or graduation plan.",
    ]
    return "\n".join(lines)


@app.post("/api/chat")
async def chat_endpoint(
    data: ChatRequest,
    current_user: Optional[Dict[str, Any]] = Depends(get_optional_user),
):
    query = data.message.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    major = data.major or "عام"
    language = data.language or "ar"
    session_id = (data.session_id or "default").strip() or "default"
    use_rag = True if data.use_rag is None else bool(data.use_rag)
    top_k = max(1, min(int(data.top_k or 5), 20))

    plan_context = _build_student_plan_context(current_user, language)
    system_extra = (
        f"Student's university major: '{major}'. "
        f"Preferred response language: {'Arabic' if language == 'ar' else 'English'} "
        "(or match the user's message language when clearer)."
    )
    if plan_context:
        system_extra = f"{system_extra}\n\n{plan_context}"

    try:
        assistant = get_integrated_assistant()
        result = assistant.ask(
            query,
            session_id=session_id,
            top_k=top_k,
            use_rag=use_rag,
            system_extra=system_extra,
            history=data.history or [],
            source_filter=data.source_filter,
        )
        return {
            "reply": result.answer,
            "major": major,
            "session_id": result.session_id,
            "model": result.model,
            "citations": result.citations,
            "retrieved_count": len(result.retrieved_chunks),
        }
    except Exception as exc:
        print(f"[UNIMATE RAG+CHAT WARNING] Falling back to legacy ai_model: {exc}")
        reply = ai_model.get_ai_response(
            prompt=query,
            major=major,
            language=language,
        )
        return {
            "reply": reply,
            "major": major,
            "session_id": session_id,
            "citations": [],
            "retrieved_count": 0,
        }


@app.post("/api/chat/reset")
async def reset_chat_session(data: SessionResetRequest):
    assistant = get_integrated_assistant()
    assistant.reset_session(data.session_id)
    return {"success": True, "session_id": data.session_id}


@app.get("/api/chat/memory/{session_id}")
async def get_chat_memory(session_id: str):
    assistant = get_integrated_assistant()
    state = assistant.context_manager.get_session(session_id)
    return {
        "session_id": state.session_id,
        "rolling_summary": state.rolling_summary,
        "recent_messages_count": len(state.recent_messages),
        "total_messages_seen": state.total_messages_seen,
        "updated_at": state.updated_at,
    }

# -----------------------------------------------------------------
# Local BERT Prerequisite Timing Classifier (ML)
# -----------------------------------------------------------------
_PREREQ_MODEL_DIR = os.environ.get(
    "PREREQ_MODEL_DIR",
    os.path.join(BASE_DIR, "ML"),
)
_PREREQ_LABELS_AR = {
    "before": "متطلب سابق (يجب اجتيازه قبل تسجيل المادة)",
    "before_or_concurrent": "متطلب سابق أو متزامن (يمكن دراسته قبل المادة أو معها في نفس الفصل)",
    "concurrent": "متطلب متزامن (يُدرس مع المادة في نفس الفصل)",
}
_PREREQ_LABELS_EN = {
    "before": "Prerequisite (must be completed before taking the course)",
    "before_or_concurrent": "Prerequisite or Concurrent (can be taken before or alongside)",
    "concurrent": "Concurrent (must be taken in the same semester)",
}
_prereq_tokenizer = None
_prereq_model = None
_prereq_torch = None


def _resolve_prereq_model_dir() -> str:
    env_dir = os.environ.get("PREREQ_MODEL_DIR", "").strip()
    candidates = [
        env_dir,
        os.path.join(BASE_DIR, "ML"),
        os.path.join(BASE_DIR, "ml"),
    ]
    for path in candidates:
        if path and os.path.isdir(path) and os.path.isfile(os.path.join(path, "config.json")):
            return path
    return env_dir or os.path.join(BASE_DIR, "ML")


def _run_prereq_prediction(text: str) -> Dict[str, Any]:
    global _prereq_tokenizer, _prereq_model, _prereq_torch
    if _prereq_tokenizer is None or _prereq_model is None:
        model_dir = _resolve_prereq_model_dir()
        if not os.path.isdir(model_dir):
            raise FileNotFoundError(
                f"مجلد الموديل غير موجود على السيرفر: {model_dir} — تأكد من رفع مجلد ML/Fine-tuning-lora إلى المستودع على GitHub/Render"
            )
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        _prereq_torch = torch
        _prereq_tokenizer = AutoTokenizer.from_pretrained(model_dir)
        _prereq_model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        _prereq_model.eval()

    inputs = _prereq_tokenizer(
        text,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    with _prereq_torch.no_grad():
        outputs = _prereq_model(**inputs)
        probs = _prereq_torch.softmax(outputs.logits, dim=-1)[0]

    id2label = _prereq_model.config.id2label
    probabilities: Dict[str, float] = {}
    best_idx = int(_prereq_torch.argmax(probs).item())
    for idx, prob in enumerate(probs.tolist()):
        label = id2label.get(idx) or id2label.get(str(idx)) or str(idx)
        probabilities[label] = round(prob * 100, 2)

    best_label = id2label.get(best_idx) or id2label.get(str(best_idx)) or str(best_idx)
    return {
        "input": text,
        "label": best_label,
        "label_ar": _PREREQ_LABELS_AR.get(best_label, best_label),
        "label_en": _PREREQ_LABELS_EN.get(best_label, best_label),
        "confidence": probabilities[best_label],
        "probabilities": probabilities,
    }


@app.post("/api/prereq/predict")
async def predict_prerequisite(data: PrereqRequest):
    text = (data.text or "").strip()
    if not text:
        parts = [p.strip() for p in (data.source_course or "", data.target_course or "") if p and p.strip()]
        text = " -> ".join(parts)
    if not text:
        raise HTTPException(status_code=400, detail="يرجى إدخال نص المتطلب أو رموز المواد")
    try:
        return _run_prereq_prediction(text)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"خطأ في تشغيل الموديل المحلي: {str(e)}")


class PassedCourseRequest(BaseModel):
    course_id: str
    passed: bool = True


def _load_study_plan_courses() -> List[Dict[str, Any]]:
    """Loads and merges Arabic (Study_Plan.csv) and English (Study_Plan_EN.csv) study plans."""
    ar_path = os.path.join(BASE_DIR, "Study_Plan.csv")
    en_path = os.path.join(BASE_DIR, "Study_Plan_EN.csv")

    en_names: Dict[str, str] = {}
    if os.path.exists(en_path):
        with open(en_path, "r", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                cid = (row.get("Course_ID") or "").strip()
                if cid:
                    en_names[cid] = (row.get("Course_Name") or "").strip()

    courses: List[Dict[str, Any]] = []
    source_path = ar_path if os.path.exists(ar_path) else en_path
    if not os.path.exists(source_path):
        return courses

    with open(source_path, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            cid = (row.get("Course_ID") or "").strip()
            if not cid:
                continue
            name_ar = (row.get("Course_Name") or "").strip()
            name_en = en_names.get(cid, name_ar)
            try:
                credit = int(float(row.get("Credit") or 0))
            except ValueError:
                credit = 0
            try:
                level = int(float(row.get("Level") or 1))
            except ValueError:
                level = 1
            raw_prereq = (row.get("Prerequisite") or "").strip()
            if not raw_prereq or raw_prereq.upper() == "NULL":
                prereqs: List[str] = []
            else:
                prereqs = [p.strip() for p in raw_prereq.split(",") if p.strip() and p.strip().upper() != "NULL"]

            courses.append({
                "course_id": cid,
                "name_ar": name_ar,
                "name_en": name_en,
                "credit": credit,
                "level": level,
                "prerequisites": prereqs,
            })
    return courses


@app.get("/api/study-plan")
async def get_study_plan():
    return {"courses": _load_study_plan_courses()}


@app.get("/api/prereq/passed")
async def get_passed_courses(current_user: Dict[str, Any] = Depends(get_current_user)):
    passed = database.get_user_passed_courses(current_user["id"])
    return {"passed_courses": passed}


@app.post("/api/prereq/passed")
async def update_passed_course(
    data: PassedCourseRequest,
    current_user: Dict[str, Any] = Depends(get_current_user),
):
    cid = (data.course_id or "").strip()
    if not cid:
        raise HTTPException(status_code=400, detail="Course ID is required")
    passed = database.set_user_passed_course(current_user["id"], cid, data.passed)
    return {"passed_courses": passed}

# -----------------------------------------------------------------
# GPA calculator (unchanged logic, just kept here)
# -----------------------------------------------------------------
GRADE_POINTS_5 = {
    "A+": 5.0, "A": 4.75, "B+": 4.5, "B": 4.0,
    "C+": 3.5, "C": 3.0, "D+": 2.5, "D": 2.0, "F": 1.0, "IP": None,
}

GRADE_POINTS_4 = {
    "A+": 4.0, "A": 4.0, "A-": 3.7, "B+": 3.3, "B": 3.0,
    "B-": 2.7, "C+": 2.3, "C": 2.0, "C-": 1.7, "D+": 1.3,
    "D": 1.0, "F": 0.0, "IP": None,
}

@app.post("/api/gpa/calculate")
async def calculate_gpa(data: GpaRequest):
    scale = data.scale
    grade_map = GRADE_POINTS_5 if scale == 5.0 else GRADE_POINTS_4
    current_points = 0.0
    current_credits = 0.0
    details = []
    for c in data.courses:
        pts = grade_map.get(c.grade.upper(), 0.0)
        if pts is not None:
            course_pts = pts * c.credits
            current_points += course_pts
            current_credits += c.credits
            details.append({
                "course": c.name,
                "credits": c.credits,
                "grade": c.grade,
                "points_per_credit": pts,
                "total_points": course_pts,
            })
    semester_gpa = round(current_points / current_credits, 2) if current_credits > 0 else 0.0
    total_prev_points = (data.previous_gpa or 0.0) * (data.previous_credits or 0.0)
    total_cum_credits = (data.previous_credits or 0.0) + current_credits
    total_cum_points = total_prev_points + current_points
    cumulative_gpa = round(total_cum_points / total_cum_credits, 2) if total_cum_credits > 0 else semester_gpa

    if scale == 5.0:
        if cumulative_gpa >= 4.75:
            standing, color = "ممتاز مرتفع (مرتبة الشرف الأولى)", "#10b981"
        elif cumulative_gpa >= 4.50:
            standing, color = "ممتاز (مرتبة الشرف الثانية)", "#059669"
        elif cumulative_gpa >= 3.75:
            standing, color = "جيد جداً", "#0284c7"
        elif cumulative_gpa >= 2.75:
            standing, color = "جيد", "#eab308"
        elif cumulative_gpa >= 2.00:
            standing, color = "مقبول", "#f97316"
        else:
            standing, color = "إنذار أكاديمي / ضعيف", "#ef4444"
    else:
        if cumulative_gpa >= 3.75:
            standing, color = "Excellent (First Honors)", "#10b981"
        elif cumulative_gpa >= 3.50:
            standing, color = "Very Good (Second Honors)", "#059669"
        elif cumulative_gpa >= 3.00:
            standing, color = "Good", "#0284c7"
        elif cumulative_gpa >= 2.00:
            standing, color = "Pass", "#eab308"
        else:
            standing, color = "Academic Warning", "#ef4444"

    return {
        "scale": scale,
        "semester_gpa": semester_gpa,
        "semester_credits": current_credits,
        "cumulative_gpa": cumulative_gpa,
        "total_credits": total_cum_credits,
        "standing": standing,
        "standing_color": color,
        "details": details,
    }

# -----------------------------------------------------------------
# Document upload, OCR extraction, and RAG indexing
# -----------------------------------------------------------------
def _safe_upload_path(filename: str) -> Path:
    base_name = Path(filename or "uploaded_file").name
    sanitized = re.sub(r"[^a-zA-Z0-9._\-\u0600-\u06FF]+", "_", base_name).strip("._")
    if not sanitized:
        sanitized = "uploaded_file.bin"
    return Path(UPLOAD_DIR) / sanitized


def _extract_native_pdf_preview(pdf_path: Path) -> str:
    try:
        import fitz
    except ImportError:
        return ""
    parts: list[str] = []
    doc = fitz.open(pdf_path)
    try:
        for idx in range(len(doc)):
            txt = (doc.load_page(idx).get_text("text") or "").strip()
            if txt:
                parts.append(f"[Page {idx + 1}]\n{txt}")
    finally:
        doc.close()
    return "\n\n".join(parts).strip()


def _process_uploaded_file(
    saved_path: Path,
    *,
    force_ocr: bool = False,
    index_rag: bool = True,
) -> Dict[str, Any]:
    assistant = get_integrated_assistant()
    ext = saved_path.suffix.lower()
    extracted_text = ""
    ocr_records_dicts: list[dict[str, Any]] = []
    chunks_indexed = 0
    ocr_used = False
    ocr_engine = "none"
    warnings: list[str] = []

    if ext in TEXT_EXTENSIONS:
        try:
            extracted_text = saved_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            extracted_text = saved_path.read_text(encoding="utf-8", errors="replace")
        ocr_engine = "text"
        if index_rag and extracted_text.strip():
            chunks_indexed = assistant.rag_engine.ingest_text(
                extracted_text,
                source=str(saved_path),
                modality="text_document",
                extra_metadata={"file_extension": ext},
            )
    elif ext in IMAGE_EXTENSIONS:
        ocr_used = True
        try:
            records = assistant.ocr_processor.process_image(saved_path)
            ocr_records_dicts = [r.to_dict() for r in records]
            extracted_text = "\n\n".join(
                r.extracted_text for r in records if r.extracted_text.strip()
            ).strip()
            if records:
                ocr_engine = str(records[0].metadata.get("ocr_engine", "ocr"))
            if index_rag and records:
                chunks_indexed = assistant.rag_engine.ingest_ocr_records(records)
        except OCRError as exc:
            warnings.append(str(exc))
            ocr_engine = "unavailable"
    elif ext in PDF_EXTENSIONS:
        native_pages: list[tuple[int, str]] = []
        native_text = ""
        if not force_ocr:
            try:
                import fitz
                doc = fitz.open(saved_path)
                try:
                    if getattr(doc, "is_encrypted", False) and not doc.authenticate(""):
                        warnings.append(f"PDF '{saved_path.name}' is encrypted and cannot be read.")
                    else:
                        for idx in range(len(doc)):
                            txt = (doc.load_page(idx).get_text("text") or "").strip()
                            if txt:
                                native_pages.append((idx + 1, txt))
                finally:
                    doc.close()
                native_text = "\n\n".join(
                    f"[Page {page_no}]\n{txt}" for page_no, txt in native_pages
                ).strip()
            except Exception as exc:
                warnings.append(f"Native PDF extraction note: {exc}")

        ocr_records = []
        ocr_text = ""
        try:
            ocr_records = assistant.ocr_processor.process_pdf(saved_path, force_ocr=force_ocr)
            if ocr_records:
                ocr_used = True
                ocr_records_dicts = [r.to_dict() for r in ocr_records]
                ocr_text = "\n\n".join(
                    f"[OCR Page {r.page_or_frame}]\n{r.extracted_text}"
                    for r in ocr_records
                    if r.extracted_text.strip()
                ).strip()
                ocr_engine = str(ocr_records[0].metadata.get("ocr_engine", "ocr"))
        except OCRError as exc:
            warnings.append(str(exc))
            ocr_engine = "native_pdf" if native_text else "unavailable"

        if not ocr_used and native_text:
            ocr_engine = "native_pdf"

        extracted_text = "\n\n".join(part for part in (native_text, ocr_text) if part).strip()

        if index_rag:
            try:
                for page_no, page_txt in native_pages:
                    chunks_indexed += assistant.rag_engine.ingest_text(
                        page_txt,
                        source=str(saved_path),
                        modality="pdf_text",
                        page_or_frame=page_no,
                        extra_metadata={"file_extension": ".pdf"},
                    )
                if ocr_records:
                    chunks_indexed += assistant.rag_engine.ingest_ocr_records(ocr_records)
            except Exception as exc:
                warnings.append(str(exc))
    else:
        warnings.append(f"Unsupported file type '{ext}' for automatic OCR/RAG indexing.")

    return {
        "extracted_text": extracted_text,
        "chunks_indexed": chunks_indexed,
        "ocr_records": ocr_records_dicts,
        "ocr_used": ocr_used,
        "ocr_engine": ocr_engine,
        "vector_backend": assistant.rag_engine.vector_backend_name,
        "warnings": warnings,
    }


@app.post("/api/upload")
async def upload_document(
    file: UploadFile = File(...),
    force_ocr: bool = False,
    index_rag: bool = True,
):
    try:
        content = await file.read()
        saved_path = _safe_upload_path(file.filename or "uploaded_file")
        saved_path.write_bytes(content)

        processed = _process_uploaded_file(
            saved_path,
            force_ocr=force_ocr,
            index_rag=index_rag,
        )
        extracted_text = processed["extracted_text"]
        if not extracted_text:
            extracted_text = (
                f"تم استلام الملف ({file.filename}) بحجم {round(len(content)/1024, 1)} كيلوبايت."
            )
            if processed["warnings"]:
                extracted_text += "\n" + "\n".join(processed["warnings"])

        preview = extracted_text[:1500] if len(extracted_text) > 1500 else extracted_text
        return {
            "success": True,
            "filename": file.filename,
            "stored_path": str(saved_path),
            "size": len(content),
            "preview": preview,
            "extracted_chars": len(processed["extracted_text"]),
            "chunks_indexed": processed["chunks_indexed"],
            "ocr_records": len(processed["ocr_records"]),
            "ocr_used": processed["ocr_used"],
            "ocr_engine": processed["ocr_engine"],
            "vector_backend": processed["vector_backend"],
            "warnings": processed["warnings"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/ocr/extract")
async def ocr_extract_endpoint(
    file: UploadFile = File(...),
    force_ocr: bool = Form(False),
    index_rag: bool = Form(True),
):
    content = await file.read()
    saved_path = _safe_upload_path(file.filename or "ocr_input.png")
    saved_path.write_bytes(content)

    ext = saved_path.suffix.lower()
    if ext not in (IMAGE_EXTENSIONS | PDF_EXTENSIONS):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported extension '{ext}'. Supported: {sorted(IMAGE_EXTENSIONS | PDF_EXTENSIONS)}",
        )

    processed = _process_uploaded_file(saved_path, force_ocr=force_ocr, index_rag=index_rag)
    return {
        "success": True,
        "filename": file.filename,
        "ocr_engine": processed["ocr_engine"],
        "chunks_indexed": processed["chunks_indexed"],
        "records": processed["ocr_records"],
        "extracted_text": processed["extracted_text"],
        "warnings": processed["warnings"],
    }


@app.post("/api/rag/ingest")
async def rag_ingest_text(data: RagIngestTextRequest):
    if not data.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    assistant = get_integrated_assistant()
    chunks = assistant.rag_engine.ingest_text(
        data.text,
        source=data.source or "manual_input.txt",
        modality=data.modality or "text_document",
    )
    return {
        "success": True,
        "source": data.source,
        "chunks_indexed": chunks,
        "total_indexed_chunks": assistant.rag_engine.vector_store.count(),
        "vector_backend": assistant.rag_engine.vector_backend_name,
    }


@app.post("/api/rag/query")
async def rag_query_endpoint(data: RagQueryRequest):
    if not data.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    assistant = get_integrated_assistant()
    results = assistant.rag_engine.retrieve(
        data.query,
        top_k=max(1, min(data.top_k, 20)),
        min_score=data.min_score,
        modality_filter=data.modality_filter,
    )
    return {
        "query": data.query,
        "count": len(results),
        "vector_backend": assistant.rag_engine.vector_backend_name,
        "results": [
            {
                "chunk_id": r.chunk_id,
                "source": Path(r.source).name,
                "modality": r.modality,
                "page_or_frame": r.page_or_frame,
                "chunk_index": r.chunk_index,
                "score": round(r.score, 4),
                "citation": r.format_citation(),
                "text": r.text,
            }
            for r in results
        ],
    }


@app.get("/api/rag/stats")
async def rag_stats_endpoint():
    assistant = get_integrated_assistant()
    return {
        "indexed_chunks": assistant.rag_engine.vector_store.count(),
        "vector_backend": assistant.rag_engine.vector_backend_name,
        "ocr_engine": assistant.ocr_processor.active_engine_name(),
        "rag_persist_dir": str(assistant.rag_engine.persist_dir),
        "sessions_dir": str(assistant.context_manager.config.storage_dir),
    }

@app.post("/api/flashcards/generate")
async def generate_flashcards(data: Dict[str, Any] = Body(...)):
    topic = data.get("topic", "مفاهيم التخصص الجامعي")
    cards = [
        {
            "id": 1,
            "question": f"ما هو التعريف الأكاديمي الأساسي لـ ({topic})؟",
            "answer": f"هو إطار منهجي متكامل يهدف إلى دراسة وتطبيق مبادئ {topic} وفق المعايير الأكاديمية المعتمدة.",
            "category": "مفاهيم أساسية",
        },
        {
            "id": 2,
            "question": f"ما هي الفروقات الجوهرية والخصائص المميزة لـ ({topic})؟",
            "answer": "تتميز بالكفاءة العالية، وضوح البنية الهيكلية، وسهولة التطبيق العملي في المقررات والمشاريع.",
            "category": "مقارنات وتحليل",
        },
        {
            "id": 3,
            "question": f"كيف يتم تطبيق مبادئ ({topic}) في الاختبارات والواجبات؟",
            "answer": "من خلال الحل المنهجي خطوة بخطوة مع توضيح التعاريف والمصطلحات والتحقق من صحة المخرجات.",
            "category": "تطبيقات واختبارات",
        },
        {
            "id": 4,
            "question": f"ما هو السؤال الأكثر شيوعاً حول ({topic})؟",
            "answer": "المقارنة بين المزايا والعيوب وتوضيح متى يُفضل تطبيق كل منهج أو خوارزمية.",
            "category": "أسئلة شائعة",
        },
    ]
    return {"topic": topic, "flashcards": cards}

@app.post("/api/quiz/generate")
async def generate_quiz(data: Dict[str, Any] = Body(...)):
    topic = data.get("topic", "المفاهيم الأكاديمية والتخصص")
    questions = [
        {
            "id": 1,
            "question": f"في سياق دراسة {topic}، ما هو المبدأ الأساسي لتحقيق أعلى كفاءة وجودة؟",
            "options": [
                "الفهم المنهجي وتطبيق معايير التحليل والدقة",
                "الحفظ العشوائي بدون تطبيق عملي",
                "تجاهل خطوات الحل الرياضية والبرمجية",
                "الاعتماد على إجابات غير موثقة علمياً",
            ],
            "correct": 0,
            "explanation": "الفهم المنهجي والتحليل الدقيق هما أساس التفوق في المقررات الجامعية.",
        },
        {
            "id": 2,
            "question": "ما هي الفائدة الأساسية للتوثيق العلمي بنظام APA في الأبحاث والواجبات؟",
            "options": [
                "حفظ الأمانة العلمية وتسهيل وصول القارئ للمصادر",
                "زيادة عدد صفحات البحث دون محتوى",
                "إلغاء قائمة المراجع في نهاية البحث",
                "تغيير محتوى النتائج دون تدقيق",
            ],
            "correct": 0,
            "explanation": "التوثيق العلمي المعتمد يضمن الأمانة العلمية ويوفر مرجعية دقيقة للمعلومات.",
        },
        {
            "id": 3,
            "question": "أي من الاستراتيجيات التالية هو الأفضل لتثبيت المعلومات قبل الاختبارات النهائية؟",
            "options": [
                "القراءة السريعة ليلة الاختبار فقط",
                "الاسترجاع النشط والتكرار المتباعد (Active Recall & Spaced Repetition)",
                "إعادة كتابة المحاضرة حرفياً دون فهم",
                "تجنب حل أي نماذج سابقة",
            ],
            "correct": 1,
            "explanation": "أثبتت الأبحاث الإدراكية أن التكرار المتباعد والاسترجاع النشط يرفعان معدل التذكر لأكثر من 85%.",
        },
    ]
    return {"topic": topic, "questions": questions}

# -----------------------------------------------------------------
# Front‑end serving & health check
# -----------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>Unimate is starting up… Please refresh in a moment.</h1>")

@app.get("/api/health")
async def health_check():
    db_status = "PostgreSQL" if os.environ.get("DATABASE_URL") else "SQLite"
    rag_info: Dict[str, Any] = {}
    try:
        assistant = get_integrated_assistant()
        rag_info = {
            "rag_chunks": assistant.rag_engine.vector_store.count(),
            "vector_backend": assistant.rag_engine.vector_backend_name,
            "ocr_engine": assistant.ocr_processor.active_engine_name(),
        }
    except Exception as exc:
        rag_info = {"rag_error": str(exc)}
    return {
        "status": "ok",
        "app": "UNIMATE",
        "version": "2.1.0",
        "database": db_status,
        **rag_info,
    }

# -----------------------------------------------------------------
# Run server when executed directly (local dev only)
# -----------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 8000))
