"""
UNIMATE - Your Smart University Assistant
Backend Server powered by FastAPI with SQLite Authentication
"""

import os
import sys
import json
import sqlite3
import hashlib
import secrets
from datetime import datetime
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, Depends, Header
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# Ensure utf-8 output in Windows terminals
try:
    if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

app = FastAPI(title="UNIMATE API", description="Smart University Assistant Backend with SQL Authentication")

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
DB_PATH = os.path.join(BASE_DIR, "unimate.db")

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")


# ===================================================================
# SQL DATABASE (SQLite) SETUP & HELPERS
# ===================================================================

def hash_password(password: str) -> str:
    """Hash password using SHA-256 with salt."""
    salt = "unimate_salt_2025"
    return hashlib.sha256((password + salt).encode('utf-8')).hexdigest()


def get_db():
    conn = sqlite3.connect(DB_PATH, timeout=30.0, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initializes database tables for users, sessions, and academic records."""
    conn = get_db()
    try:
        cursor = conn.cursor()
        
        # 1. Users Table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                full_name TEXT NOT NULL,
                password_hash TEXT NOT NULL,
                major TEXT NOT NULL DEFAULT 'علوم الحاسب وتقنية المعلومات',
                email TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        
        # 2. Sessions Table for Authentication Tokens
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                token TEXT PRIMARY KEY,
                user_id INTEGER NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
            )
        """)

        # Seed or repair default student account
        cursor.execute("SELECT id FROM users WHERE LOWER(username) = 'student'")
        if not cursor.fetchone():
            cursor.execute(
                "INSERT INTO users (username, full_name, password_hash, major, email) VALUES (?, ?, ?, ?, ?)",
                ("student", "طالب جامعي", hash_password("123456"), "علوم الحاسب وتقنية المعلومات", "student@university.edu.sa")
            )
        else:
            cursor.execute(
                "UPDATE users SET full_name = ?, major = ? WHERE LOWER(username) = 'student'",
                ("طالب جامعي", "علوم الحاسب وتقنية المعلومات")
            )
        
        # Also seed Arabic username 'طالب'
        cursor.execute("SELECT id FROM users WHERE username = 'طالب'")
        if not cursor.fetchone():
            cursor.execute(
                "INSERT INTO users (username, full_name, password_hash, major, email) VALUES (?, ?, ?, ?, ?)",
                ("طالب", "طالب جامعي", hash_password("123456"), "علوم الحاسب وتقنية المعلومات", "student@university.edu.sa")
            )

        conn.commit()
    finally:
        conn.close()


init_db()


# Dependency to get current user from token
def get_current_user(authorization: Optional[str] = Header(None)) -> Optional[Dict[str, Any]]:
    if not authorization:
        return None
    token = authorization.replace("Bearer ", "").strip()
    if not token:
        return None
    
    conn = get_db()
    try:
        cursor = conn.cursor()
        cursor.execute("""
            SELECT u.id, u.username, u.full_name, u.major, u.email, u.created_at
            FROM users u
            JOIN sessions s ON u.id = s.user_id
            WHERE s.token = ?
        """, (token,))
        row = cursor.fetchone()
        if row:
            return dict(row)
        return None
    finally:
        conn.close()


# ===================================================================
# AUTHENTICATION MODELS & ENDPOINTS (SQL)
# ===================================================================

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


@app.post("/api/auth/register")
async def register(data: RegisterRequest):
    username = data.username.strip()
    full_name = data.full_name.strip()
    password = data.password.strip()
    major = data.major.strip() if data.major else "علوم الحاسب وتقنية المعلومات"
    email = data.email.strip() if data.email else None

    if not username or not password or not full_name:
        raise HTTPException(status_code=400, detail="يرجى ملء جميع الحقول المطلوبة")

    if len(password) < 4:
        raise HTTPException(status_code=400, detail="كلمة المرور يجب أن تكون 4 أحرف أو أرقام على الأقل")

    conn = get_db()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT id FROM users WHERE LOWER(TRIM(username)) = LOWER(TRIM(?))", (username,))
        if cursor.fetchone():
            raise HTTPException(status_code=400, detail="اسم المستخدم مسجل مسبقاً، اختر اسماً آخر")

        pwd_hash = hash_password(password)
        cursor.execute(
            "INSERT INTO users (username, full_name, password_hash, major, email) VALUES (?, ?, ?, ?, ?)",
            (username, full_name, pwd_hash, major, email)
        )
        user_id = cursor.lastrowid

        # Create session token
        token = secrets.token_hex(24)
        cursor.execute("INSERT INTO sessions (token, user_id) VALUES (?, ?)", (token, user_id))
        conn.commit()

        return {
            "success": True,
            "message": "تم إنشاء الحساب بنجاح",
            "token": token,
            "user": {
                "id": user_id,
                "username": username,
                "full_name": full_name,
                "major": major,
                "email": email
            }
        }
    finally:
        conn.close()


@app.post("/api/auth/login")
async def login(data: LoginRequest):
    username = data.username.strip()
    password = data.password.strip()

    if not username or not password:
        raise HTTPException(status_code=400, detail="يرجى إدخال اسم المستخدم وكلمة المرور")

    conn = get_db()
    try:
        cursor = conn.cursor()
        pwd_hash = hash_password(password)
        # Flexible match: username, full name, or email (case-insensitive)
        cursor.execute("""
            SELECT id, username, full_name, major, email
            FROM users
            WHERE (LOWER(TRIM(username)) = LOWER(TRIM(?))
                OR LOWER(TRIM(full_name)) = LOWER(TRIM(?))
                OR LOWER(TRIM(email)) = LOWER(TRIM(?)))
              AND password_hash = ?
        """, (username, username, username, pwd_hash))
        user_row = cursor.fetchone()

        if not user_row:
            # Check if user exists with another password or not at all
            cursor.execute("""
                SELECT id FROM users
                WHERE LOWER(TRIM(username)) = LOWER(TRIM(?))
                   OR LOWER(TRIM(full_name)) = LOWER(TRIM(?))
                   OR LOWER(TRIM(email)) = LOWER(TRIM(?))
            """, (username, username, username))
            exists = cursor.fetchone()

            if not exists:
                raise HTTPException(
                    status_code=401, 
                    detail="اسم المستخدم غير مسجل، يمكنك الضغط على 'إنشاء حساب جديد' للتسجيل فوراً."
                )
            else:
                raise HTTPException(status_code=401, detail="كلمة المرور غير صحيحة، يرجى التأكد منها.")

        user = dict(user_row)
        token = secrets.token_hex(24)
        cursor.execute("INSERT INTO sessions (token, user_id) VALUES (?, ?)", (token, user["id"]))
        conn.commit()

        return {
            "success": True,
            "message": "تم تسجيل الدخول بنجاح",
            "token": token,
            "user": user
        }
    finally:
        conn.close()


@app.get("/api/auth/me")
async def get_me(authorization: Optional[str] = Header(None)):
    user = get_current_user(authorization)
    if not user:
        raise HTTPException(status_code=401, detail="غير مسجل الدخول")
    return {"success": True, "user": user}


@app.post("/api/auth/update-major")
async def update_major(data: UpdateMajorRequest, authorization: Optional[str] = Header(None)):
    user = get_current_user(authorization)
    if not user:
        raise HTTPException(status_code=401, detail="يرجى تسجيل الدخول أولاً لتحديث التخصص")

    new_major = data.major.strip()
    if not new_major:
        raise HTTPException(status_code=400, detail="التخصص لا يمكن أن يكون فارغاً")

    conn = get_db()
    try:
        cursor = conn.cursor()
        cursor.execute("UPDATE users SET major = ? WHERE id = ?", (new_major, user["id"]))
        conn.commit()
        return {"success": True, "major": new_major, "message": "تم تحديث التخصص الجامعي بنجاح"}
    finally:
        conn.close()


@app.post("/api/auth/logout")
async def logout(authorization: Optional[str] = Header(None)):
    if authorization:
        token = authorization.replace("Bearer ", "").strip()
        conn = get_db()
        try:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM sessions WHERE token = ?", (token,))
            conn.commit()
        finally:
            conn.close()
    return {"success": True, "message": "تم تسجيل الخروج بنجاح"}


# ===================================================================
# ACADEMIC MODELS & ENDPOINTS
# ===================================================================

class ChatRequest(BaseModel):
    message: str
    history: Optional[List[Dict[str, str]]] = []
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


GRADE_POINTS_5 = {
    "A+": 5.0, "A": 4.75, "B+": 4.5, "B": 4.0,
    "C+": 3.5, "C": 3.0, "D+": 2.5, "D": 2.0, "F": 1.0, "IP": None
}

GRADE_POINTS_4 = {
    "A+": 4.0, "A": 4.0, "A-": 3.7, "B+": 3.3, "B": 3.0,
    "B-": 2.7, "C+": 2.3, "C": 2.0, "C-": 1.7, "D+": 1.3,
    "D": 1.0, "F": 0.0, "IP": None
}


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<h1>Unimate is starting up... Please refresh in a moment.</h1>")


@app.get("/api/health")
async def health_check():
    return {"status": "ok", "app": "UNIMATE", "version": "2.0.0", "database": "sqlite3"}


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
                "total_points": course_pts
            })

    semester_gpa = round(current_points / current_credits, 2) if current_credits > 0 else 0.0

    total_prev_points = (data.previous_gpa or 0.0) * (data.previous_credits or 0.0)
    total_cum_credits = (data.previous_credits or 0.0) + current_credits
    total_cum_points = total_prev_points + current_points
    cumulative_gpa = round(total_cum_points / total_cum_credits, 2) if total_cum_credits > 0 else semester_gpa

    if scale == 5.0:
        if cumulative_gpa >= 4.75:
            standing = "ممتاز مرتفع (مرتبة الشرف الأولى)"
            color = "#10b981"
        elif cumulative_gpa >= 4.50:
            standing = "ممتاز (مرتبة الشرف الثانية)"
            color = "#059669"
        elif cumulative_gpa >= 3.75:
            standing = "جيد جداً"
            color = "#0284c7"
        elif cumulative_gpa >= 2.75:
            standing = "جيد"
            color = "#eab308"
        elif cumulative_gpa >= 2.00:
            standing = "مقبول"
            color = "#f97316"
        else:
            standing = "إنذار أكاديمي / ضعيف"
            color = "#ef4444"
    else:
        if cumulative_gpa >= 3.75:
            standing = "Excellent (First Honors)"
            color = "#10b981"
        elif cumulative_gpa >= 3.50:
            standing = "Very Good (Second Honors)"
            color = "#059669"
        elif cumulative_gpa >= 3.00:
            standing = "Good"
            color = "#0284c7"
        elif cumulative_gpa >= 2.00:
            standing = "Pass"
            color = "#eab308"
        else:
            standing = "Academic Warning"
            color = "#ef4444"

    return {
        "scale": scale,
        "semester_gpa": semester_gpa,
        "semester_credits": current_credits,
        "cumulative_gpa": cumulative_gpa,
        "total_credits": total_cum_credits,
        "standing": standing,
        "standing_color": color,
        "details": details
    }


def generate_major_academic_guide(query: str, major: str, lang: str) -> str:
    """
    Returns curated academic assistance and study guidance tailored to the student's major.
    """
    q_lower = query.lower().strip()
    is_ar = lang == "ar" or any("\u0600" <= c <= "\u06FF" for c in query)

    if any(k in q_lower for k in ["تلخيص", "لخص", "ملخص", "summarize", "summary"]):
        if is_ar:
            return f"""### 📚 ملخص المحتوى الأكاديمي لمقررات ({major})

أهلاً بك يا زميل! إليك ملخص منظم لمساعدتك في الاستيعاب والمذاكرة:

#### 🎯 الفكرة الجوهرية (Core Concept)
المفهوم يتمحور حول فهم الأسس الأكاديمية والتطبيق العملي لموضوعك في تخصص **{major}**.

#### 📌 أهم النقاط والمحاور:
1. **التعريف والمفهوم الأساسي:** صياغة علمية مباشرة ومحددة.
2. **الخصائص والوظائف الأساسية:** كيفية ترابط العناصر وتأثيرها الأكاديمي.
3. **التطبيقات العملية والميدانية:** أمثلة حية تربط الجانب النظري بالعملي.
4. **نقاط التركيز في الاختبارات:** الفروقات الجوهرية والأسئلة الشائعة.

💡 **نصيحة للمذاكرة:** راجع المصطلحات الدقيقة باللغة الإنجليزية وتأكد من تطبيق القوانين/المفاهيم خطوة بخطوة."""
        else:
            return f"""### 📚 Academic Summary ({major})

Key academic takeaway structured for study review:

#### 🎯 Core Concept
Essential fundamentals tailored to your university curriculum in **{major}**.

#### 📌 High-Yield Exam Breakdown:
1. **Definition & Framework:** Core terminology without filler.
2. **Key Mechanisms:** How concepts integrate theoretically.
3. **Applications:** Real-world case studies for university coursework."""

    if any(k in q_lower for k in ["apa", "توثيق", "مراجع", "citation", "مرجع"]):
        return f"""### 🎓 دليل التوثيق الأكاديمي (APA 7th Edition) لطلبة ({major})

إليك الصيغ المعتمدة لتوثيق المصادر والبحوث الأكاديمية:

#### 1️⃣ توثيق كتاب (Book):
* `اسم العائلة، الحرف الأول. (السنة). عنوان الكتاب بخط مائل (الطبعة). دار النشر.`
* **مثال:** العتيبي، س. (2023). *مناهج البحث وتطبيقاته الأكاديمية*. دار المسيرة.

#### 2️⃣ توثيق مقال علمي (Journal Article with DOI):
* `Author, A. (Year). Article title. *Journal Title*, Volume(Issue), Pages. DOI`

#### 3️⃣ التوثيق داخل النص (In-Text):
* (اسم العائلة، السنة) أو Author (Year)"""

    if any(k in q_lower for k in ["جدول", "خطة", "مذاكرة", "دراسة", "فاينل", "schedule"]):
        return f"""### 📅 جدول المذاكرة المقترح لمقررات ({major})

| الفترة | النشاط الأكاديمي | التقنية المقترحة |
| :--- | :--- | :--- |
| **الصباح (9ص - 12م)** | مراجعة الفصول والمفاهيم التأسيسية | تقنية بومودورو (25د تركيز + 5د راحة) |
| **العصر (3م - 6م)** | حل تمارين وتطبيقات عملية وشيتات | استرجاع نشط (Active Recall) |
| **المساء (8م - 10م)** | نماذج اختبارات سابقة وبطاقات استذكار | حل امتحانات بمهلة زمنية |

> يمكنك استخدام **مؤقت بومودورو** و**بطاقات الاستذكار** من القائمة الجانبية لتنظيم جلساتك!"""

    if any(k in q_lower for k in ["كود", "برمجة", "python", "java", "c++", "خوارزمية", "sql"]):
        return f"""### 💻 مرجع المفاهيم البرمجية والبيانات ({major})

```python
# مثال عملي منظم
def analyze_data(items: list) -> dict:
    \"\"\"دالة تحليل البيانات وتصنيفها\"\"\"
    return {
        "count": len(items),
        "unique_elements": len(set(items)),
        "status": "Success"
    }

print(analyze_data([10, 20, 20, 30, 40]))
```
* **تعقيد الوقت (Time Complexity):** $O(N)$
* **ملاحظة:** تأكد من تنظيم الأكواد والتعليقات التوضيحية لضمان الدرجة الكاملة في الواجبات الجامعية."""

    # Default Guide
    return f"""### 🎓 دليل واستفسارات تخصص ({major})

أهلاً بك يا زميل في **Unimate**! بخصوص استفسارك:

**"{query}"**

#### 📌 التوضيح الأكاديمي:
* يرتبط هذا الموضوع بالمفاهيم الأساسية المعتمدة في مقررات **{major}**.
* احرص على التركيز على المصطلحات الدقيقة وحل النماذج والتمارين التطبيقية.
* يمكنك استخدام **حاسبة المعدل (GPA)** أو **مؤقت بومودورو** أو **صانع الاختبارات التدريبية** من القائمة لمساعدتك في إنجاز متطلباتك الدراسية."""


@app.post("/api/chat")
async def chat_endpoint(data: ChatRequest):
    query = data.message.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    reply = generate_major_academic_guide(query, data.major or "عام", data.language or "ar")
    return {"reply": reply, "major": data.major}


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
            "preview": text_content[:1000] if len(text_content) > 1000 else text_content
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/flashcards/generate")
async def generate_flashcards(data: Dict[str, Any]):
    topic = data.get("topic", "مفاهيم التخصص الجامعي")
    cards = [
        {
            "id": 1,
            "question": f"ما هو التعريف الأكاديمي الأساسي لـ ({topic})؟",
            "answer": f"هو إطار منهجي متكامل يهدف إلى دراسة وتطبيق مبادئ {topic} وفق المعايير الأكاديمية المعتمدة.",
            "category": "مفاهيم أساسية"
        },
        {
            "id": 2,
            "question": f"ما هي الفروقات الجوهرية والخصائص المميزة لـ ({topic})؟",
            "answer": "تتميز بالكفاءة العالية، وضوح البنية الهيكلية، وسهولة التطبيق العملي في المقررات والمشاريع.",
            "category": "مقارنات وتحليل"
        },
        {
            "id": 3,
            "question": f"كيف يتم تطبيق مبادئ ({topic}) في الاختبارات والواجبات؟",
            "answer": "من خلال الحل المنهجي خطوة بخطوة مع توضيح التعاريف والمصطلحات والتحقق من صحة المخرجات.",
            "category": "تطبيقات واختبارات"
        },
        {
            "id": 4,
            "question": f"ما هو السؤال الأكثر شيوعاً حول ({topic})؟",
            "answer": "المقارنة بين المزايا والعيوب وتوضيح متى يُفضل تطبيق كل منهج أو خوارزمية.",
            "category": "أسئلة شائعة"
        }
    ]
    return {"topic": topic, "flashcards": cards}


@app.post("/api/quiz/generate")
async def generate_quiz(data: Dict[str, Any]):
    topic = data.get("topic", "المفاهيم الأكاديمية والتخصص")
    questions = [
        {
            "id": 1,
            "question": f"في سياق دراسة {topic}، ما هو المبدأ الأساسي لتحقيق أعلى كفاءة وجودة؟",
            "options": [
                "الفهم المنهجي وتطبيق معايير التحليل والدقة",
                "الحفظ العشوائي بدون تطبيق عملي",
                "تجاهل خطوات الحل الرياضية والبرمجية",
                "الاعتماد على إجابات غير موثقة علمياً"
            ],
            "correct": 0,
            "explanation": "الفهم المنهجي والتحليل الدقيق هما أساس التفوق في المقررات الجامعية."
        },
        {
            "id": 2,
            "question": "ما هي الفائدة الأساسية للتوثيق العلمي بنظام APA في الأبحاث والواجبات؟",
            "options": [
                "حفظ الأمانة العلمية وتسهيل وصول القارئ للمصادر",
                "زيادة عدد صفحات البحث دون محتوى",
                "إلغاء قائمة المراجع في نهاية البحث",
                "تغيير محتوى النتائج دون تدقيق"
            ],
            "correct": 0,
            "explanation": "التوثيق العلمي المعتمد يضمن الأمانة العلمية ويوفر مرجعية دقيقة للمعلومات."
        },
        {
            "id": 3,
            "question": "أي من الاستراتيجيات التالية هو الأفضل لتثبيت المعلومات قبل الاختبارات النهائية؟",
            "options": [
                "القراءة السريعة ليلة الاختبار فقط",
                "الاسترجاع النشط والتكرار المتباعد (Active Recall & Spaced Repetition)",
                "إعادة كتابة المحاضرة حرفياً دون فهم",
                "تجنب حل أي نماذج سابقة"
            ],
            "correct": 1,
            "explanation": "أثبتت الأبحاث الإدراكية أن التكرار المتباعد والاسترجاع النشط يرفعان معدل التذكر لأكثر من 85%."
        }
    ]
    return {"topic": topic, "questions": questions}


if __name__ == "__main__":
    import uvicorn
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", 8000))
    print("=" * 60)
    print("🎓 UNIMATE - Smart University Portal with SQL Database")
    print(f"🗄️ Database: {DB_PATH}")
    print(f"🌐 Running on: http://{host}:{port}")
    print("=" * 60)
    uvicorn.run("server:app", host=host, port=port, reload=False)

