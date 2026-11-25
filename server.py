"""
UNIMATE - Smart University Assistant Backend (FastAPI)
Modularized: auth.py for JWT/Bcrypt, database.py for SQL (SQLite or Postgres), ai_model.py for AI.
"""

import os
import sys
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException, Header, Depends, UploadFile, File, Body
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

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

def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(security)) -> Dict[str, Any]:
    token = credentials.credentials
    payload = decode_access_token(token)
    if not payload or "sub" not in payload:
        raise HTTPException(status_code=401, detail="رمز الدخول غير صالح أو منتهي")
    user = database.get_user_by_id(payload["sub"])
    if not user:
        raise HTTPException(status_code=401, detail="المستخدم غير موجود")
    return user

# -----------------------------------------------------------------
# Request models
# -----------------------------------------------------------------
class RegisterRequest(BaseModel):
    username: str
    full_name: str
    password: str
    major: Optional[str] = "علوم الحاسب وتقنية المعلومات"
    email: Optional[str] = None

class LoginRequest(BaseModel):
    username: str
    password: str

class UpdateMajorRequest(BaseModel):
    major: str

class ChatRequest(BaseModel):
    message: str
    history: Optional[List[Dict[str, Any]]] = []
    major: Optional[str] = "علوم الحاسب وتقنية المعلومات"
    language: Optional[str] = "ar"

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
    # Basic validation
    if not data.username or not data.password or not data.full_name:
        raise HTTPException(status_code=400, detail="يرجى ملء جميع الحقول المطلوبة")
    if len(data.password) < 4:
        raise HTTPException(status_code=400, detail="كلمة المرور يجب أن تكون 4 أحرف أو أرقام على الأقل")
    try:
        user_info = database.register_user(
            username=data.username.strip(),
            full_name=data.full_name.strip(),
            password=data.password.strip(),
            major=data.major.strip() if data.major else "علوم الحاسب وتقنية المعلومات",
            email=data.email.strip() if data.email else None,
        )
        access_token = create_access_token({"sub": user_info["user_id"], "username": data.username})
        return {
            "success": True,
            "message": "تم إنشاء الحساب بنجاح",
            "token": access_token,
            "user": {
                "id": user_info["user_id"],
                "username": data.username,
                "full_name": data.full_name,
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
    user = database.login_user(data.username.strip(), data.password.strip())
    if not user:
        raise HTTPException(status_code=401, detail="اسم المستخدم أو كلمة المرور غير صحيحة")
    token = create_access_token({"sub": user["id"], "username": user["username"]})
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
# AI Chat endpoint (uses ai_model.get_ai_response)
# -----------------------------------------------------------------
@app.post("/api/chat")
async def chat_endpoint(data: ChatRequest):
    query = data.message.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Message cannot be empty")
    reply = ai_model.get_ai_response(
        prompt=query,
        major=data.major or "عام",
        language=data.language or "ar",
    )
    return {"reply": reply, "major": data.major}

# -----------------------------------------------------------------
# Local BERT Prerequisite Timing Classifier (ML/Fine-tuning-lora)
# -----------------------------------------------------------------
_PREREQ_MODEL_DIR = os.environ.get(
    "PREREQ_MODEL_DIR",
    os.path.join(BASE_DIR, "ML", "Fine-tuning-lora"),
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
        os.path.join(BASE_DIR, "ML", "Fine-tuning-lora"),
        os.path.join(BASE_DIR, "ml", "Fine-tuning-lora"),
        os.path.join(BASE_DIR, "ML", "fine-tuning-lora"),
        os.path.join(BASE_DIR, "Fine-tuning-lora"),
    ]
    for path in candidates:
        if path and os.path.isdir(path) and os.path.isfile(os.path.join(path, "config.json")):
            return path
    return env_dir or os.path.join(BASE_DIR, "ML", "Fine-tuning-lora")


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
# Document upload, flashcards, quiz (unchanged)
# -----------------------------------------------------------------
@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    try:
        content = await file.read()
        filename = file.filename.lower()
        text_content = ""
        if filename.endswith((".txt", ".md", ".csv", ".py")):
            text_content = content.decode("utf-8", errors="ignore")
        else:
            text_content = f"تم استلام الملف ({file.filename}) بحجم {round(len(content)/1024, 1)} كيلوبايت بنجاح."
        return {
            "success": True,
            "filename": file.filename,
            "size": len(content),
            "preview": text_content[:1000] if len(text_content) > 1000 else text_content,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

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
    return {"status": "ok", "app": "UNIMATE", "version": "2.0.0", "database": db_status}

# -----------------------------------------------------------------
# Run server when executed directly (local dev only)
# -----------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 8000))
