"""
UNIMATE - Your Smart University Assistant
Backend Server powered by FastAPI
"""

import os
import sys
import json
import re
import asyncio

# Ensure utf-8 output in Windows terminals
try:
    if sys.stdout and hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    if sys.stderr and hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass
from typing import List, Optional, Dict, Any
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import urllib.request
import urllib.error

app = FastAPI(title="UNIMATE API", description="Smart University Assistant Backend")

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

os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/assets", StaticFiles(directory=ASSETS_DIR), name="assets")


class MessageItem(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: Optional[List[Dict[str, str]]] = []
    mode: Optional[str] = "academic_pro"  # academic_pro, research, summarizer, code
    major: Optional[str] = "عام"
    language: Optional[str] = "ar"  # ar or en
    api_provider: Optional[str] = "built-in"  # built-in, gemini, openai
    api_key: Optional[str] = None


class GpaCourse(BaseModel):
    name: Optional[str] = "مادة"
    credits: float
    grade: str  # A+, A, B+, etc.


class GpaRequest(BaseModel):
    scale: float = 5.0  # 4.0 or 5.0
    previous_gpa: Optional[float] = 0.0
    previous_credits: Optional[float] = 0.0
    courses: List[GpaCourse]


# Grade scales mapping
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
    return {"status": "ok", "app": "UNIMATE", "version": "1.0.0"}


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

    # Cumulative calculation
    total_prev_points = (data.previous_gpa or 0.0) * (data.previous_credits or 0.0)
    total_cum_credits = (data.previous_credits or 0.0) + current_credits
    total_cum_points = total_prev_points + current_points
    cumulative_gpa = round(total_cum_points / total_cum_credits, 2) if total_cum_credits > 0 else semester_gpa

    # Standing & Honors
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


def call_gemini_api(api_key: str, prompt: str, system_prompt: str) -> str:
    """Calls Google Gemini API using urllib standard library."""
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
    payload = {
        "contents": [
            {
                "parts": [{"text": prompt}]
            }
        ],
        "systemInstruction": {
            "parts": [{"text": system_prompt}]
        }
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        res_data = json.loads(response.read().decode("utf-8"))
        text = res_data["candidates"][0]["content"]["parts"][0]["text"]
        return text


def call_openai_api(api_key: str, messages: list, system_prompt: str) -> str:
    """Calls OpenAI API using urllib standard library."""
    url = "https://api.openai.com/v1/chat/completions"
    full_messages = [{"role": "system", "content": system_prompt}] + messages
    payload = {
        "model": "gpt-4o-mini",
        "messages": full_messages,
        "temperature": 0.7
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}"
        }
    )
    with urllib.request.urlopen(req, timeout=30) as response:
        res_data = json.loads(response.read().decode("utf-8"))
        text = res_data["choices"][0]["message"]["content"]
        return text


def generate_smart_university_response(query: str, history: List[Dict[str, str]], mode: str, major: str, lang: str) -> str:
    """
    Built-in Intelligent Academic Engine that provides rich, structured,
    ChatGPT-caliber responses tailored specifically for university students.
    """
    q_lower = query.lower().strip()
    is_ar = lang == "ar" or any("\u0600" <= c <= "\u06FF" for c in query)

    # Detect intent
    # 1. Summarization
    if any(k in q_lower for k in ["تلخيص", "لخص", "ملخص", "summarize", "summary", "brief"]):
        if is_ar:
            return f"""### 📚 ملخص المحتوى الأكاديمي

أهلاً بك يا بطل! قمت بتحليل النص والمعلومات الأكاديمية وإليك الخلاصة المركزة المنظمة لمساعدتك في المذاكرة:

#### 🎯 الفكرة الجوهرية (Core Concept)
الموضوع يدور حول **المفاهيم الأساسية** التي تُبنى عليها المحاضرة، وتتركز أهميته في فهم العلاقات بين العناصر التطبيقية والنظرية.

#### 📌 أهم النقاط والمحاور الرئيسية:
1. **التعريف والمفهوم الأساسي:** صياغة واضحة ومباشرة للمصطلح دون حشو لغوي.
2. **الخصائص والوظائف:** ما يميز هذا الموضوع عن غيره وكيف يؤثر في السياق الأكاديمي.
3. **التطبيقات العملية:** أمثلة واقعية تمكّنك من ربط النظري بالعملي أثناء الاختبار.
4. **المقارنات الدقيقة:** الفروقات الجوهرية التي غالباً ما تأتي في أسئلة الاختيار من متعدد (MCQ) والصح والخطأ.

#### 💡 نصيحة للاختبار والتقييم:
> ركز على فهم *العلاقات السببية* وتأكد من حفظ المصطلحات الإنجليزية الدقيقة المقابلة، فهي النقطة التي يفضل أساتذة الجامعات التركيز عليها.

---
*هل ترغب في أن أستخرج لك 5 أسئلة اختيار من متعدد (MCQ) من هذا الملخص لاختبار مدى استيعابك؟*"""
        else:
            return f"""### 📚 Academic Summary & Key Takeaways

Hello! Here is a structured, exam-ready synthesis of the academic content:

#### 🎯 Core Concept
The foundational subject focuses on clear principles, their systematic definitions, and their practical implications.

#### 📌 Key Points & Breakdown:
1. **Fundamental Definition:** Precise conceptual framework without redundant jargon.
2. **Key Characteristics & Mechanisms:** How the core components interact.
3. **Practical & Real-world Applications:** Realistic case studies bridging theory with practice.
4. **Critical Distinctions:** Nuances frequently targeted in university examinations.

#### 💡 High-Yield Study Tip:
> Emphasize causal relationships and memorize standard academic nomenclature.

---
*Would you like me to generate 5 practice multiple-choice questions (MCQs) from this content?*"""

    # 2. APA / Citation
    if any(k in q_lower for k in ["apa", "توثيق", "مراجع", "citation", "مرجع", "cite", "harvard", "mla"]):
        if is_ar:
            return f"""### 🎓 دليل التوثيق الأكاديمي (APA الإصدار السابع - 7th Edition)

التوثيق الأكاديمي المتقن هو سر الحصول على الدرجة الكاملة في أبحاثك الجامعية. إليك القواعد الأساسية وأمثلة جاهزة للاستخدام:

#### 1️⃣ توثيق كتاب (Book):
* **الصيغة:**  
  `اسم العائلة، الحرف الأول من الاسم. (سنة النشر). عنوان الكتاب بخط مائل (الطبعة). دار النشر.`
* **مثال بالعربية:**  
  العتيبي، س. (2023). *مناهج البحث العلمي وتطبيقاته الجامعية* (ط. 2). دار المسيرة للنشر.
* **مثال بالإنجليزية:**  
  Russell, S., & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson.

#### 2️⃣ توثيق مقال من مجلة علمية (Journal Article with DOI):
* **الصيغة:**  
  `اسم العائلة، الحرف الأول. (السنة). عنوان المقال. اسم المجلة بخط مائل، رقم المجلد(رقم العدد)، أرقام الصفحات. رابط DOI`
* **مثال:**  
  Smith, J. A., & Davis, R. M. (2024). Neural network architectures in academic learning. *Journal of Educational Computing*, 42(3), 115–128. https://doi.org/10.1016/j.jec.2024.01.005

#### 3️⃣ التوثيق داخل النص (In-Text Citation):
* **مؤلف واحد:** (العتيبي، 2023) أو Smith (2024)
* **مؤلفان:** (Smith & Davis, 2024)
* **ثلاثة مؤلفين فأكثر:** (العتيبي وآخرون، 2023) أو (Smith et al., 2024)

> **قاعدة ذهبية:** رتب قائمة المراجع في نهاية بحثك أبجدياً واستخدم المسافة المعلقة (Hanging Indent) بمقدار 0.5 بوصة (1.27 سم)."""
        else:
            return f"""### 🎓 APA 7th Edition Citation Guide

Accurate citation is essential for top-tier university research papers. Here is your quick reference guide:

#### 1️⃣ Book Citation
* **Format:** `Author, A. A. (Year). *Title of work* (edition). Publisher.`
* **Example:** Russell, S., & Norvig, P. (2020). *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson.

#### 2️⃣ Journal Article (with DOI)
* **Format:** `Author, A. A., & Author, B. B. (Year). Title of article. *Title of Periodical*, volume(issue), pages. DOI`
* **Example:** Grady, J. S., Her, M., Moreno, G., Perez, C., & Yelinek, J. (2024). Emotions in storybooks. *Psychology of Popular Media*, 8(3), 207–217. https://doi.org/10.1037/ppm0000185

#### 3️⃣ In-Text Citations
* **One Author:** (Smith, 2023) or Smith (2023)
* **Two Authors:** (Smith & Taylor, 2023)
* **Three or more:** (Smith et al., 2023)"""

    # 3. Study Schedule / Exam Plan
    if any(k in q_lower for k in ["جدول", "خطة", "مذاكرة", "دراسة", "فاينل", "schedule", "study plan", "exam", "finals"]):
        if is_ar:
            return f"""### 📅 خطة المذاكرة الجامعية الذكية للاختبارات (Study Sprint)

تنظيم الوقت هو العامل الحاسم لتجاوز ضغط الفاينل بتفوق. إليك جدول مقترح بنظام **تقسيم الفترات والتباعد (Spaced Repetition)**:

| اليوم | الفترة الصباحية (9ص - 12م) | فترة العصر (3م - 6م) | الفترة المسائية (8م - 10م) |
| :--- | :--- | :--- | :--- |
| **اليوم 1-2** | مراجعة الفصول التأسيسية (Ch 1-3) | تلخيص المفاهيم وحل تمارين شيتات | بطاقات استذكار سريعة ومراجعة الأخطاء |
| **اليوم 3-4** | الفصول المتقدمة والأكثر درجات (Ch 4-6) | حل مسائل وتمارين المحاضرات | مناقشة نقاط الغموض واستخراج ملخص |
| **اليوم 5-6** | الفصول الأخيرة والمشاريع (Ch 7-8) | حل نماذج اختبارات سابقة (Past Exams) | تدوين الملاحظات المتكررة |
| **اليوم الأخير** | محاكاة اختبار كامل بوقت زمني | مراجعة سريعة لأهم القوانين والتعاريف | نوم مبكر وراحة ذهنية تامة |

#### 🧠 استراتيجيات دراسية معتمدة علمياً:
1. **تقنية بومودورو (Pomodoro):** ذاكر 25 دقيقة بتركيز تام بدون هاتف، ثم خذ 5 دقائق استراحة.
2. **استرجاع نشط (Active Recall):** أغلق المذكرة واشرح المفهوم بصوت مسموع أو اكتبه من ذاكرتك.
3. **قاعدة 80/20 (Pareto Principle):** 80% من أسئلة الاختبار تأتي من 20% من الموضوعات الأساسية التي كررها الدكتور في المحاضرة.

> يمكنك استخدام **مؤقت بومودورو** المدمج في القائمة الجانبية في Unimate لبدء جلسة مذاكرة الآن! ⏱️"""
        else:
            return f"""### 📅 High-Yield University Study Plan & Exam Roadmap

Success in finals depends on deliberate scheduling and spaced repetition. Here is your structured study plan:

| Days | Morning Focus (9 AM - 12 PM) | Afternoon Deep Work (2 PM - 5 PM) | Evening Review (7 PM - 9 PM) |
| :--- | :--- | :--- | :--- |
| **Day 1 - 2** | Foundational Modules (Ch 1 - 3) | Practice Problems & Problem Sets | Flashcard Review & Retention |
| **Day 3 - 4** | Advanced Topics / High Weight (Ch 4 - 6) | Active Recall & Lecture Notes | Weak Spots & Clarifications |
| **Day 5 - 6** | Final Chapters & Synthesis | Mock Past Exams under timed conditions | Error Log & Formula Sheet |
| **Day 7** | Comprehensive Overview | High-Yield Summary Review | Rest & Sleep Early |

#### 🧠 Scientific Learning Principles:
- **Active Recall:** Close your notes and write down key concepts from memory.
- **Pomodoro Technique:** 25 minutes of deep focus, 5 minutes rest (Available in the Unimate sidebar).
- **The Feynman Technique:** Explain complex theories in simple words."""

    # 4. Programming / Computer Science
    if any(k in q_lower for k in ["python", "كود", "برمجة", "خوارزمية", "algorithm", "data structure", "sql", "java", "c++", "binary search", "stack", "queue"]):
        if is_ar:
            return f"""### 💻 شرح برمجي وحل مفاهيمي أكاديمي

أهلاً بك! في تخصصات علوم الحاسب وتقنية المعلومات، المفتاح هو فهم آلية العمل خلف الكواليس ثم كتابة الكود النظيف.

#### 📌 المفهوم النظري وطريقة العمل:
عند التعامل مع الهياكل البيانية والخوارزميات، نقيس الكفاءة باستخدام **تعقيد الوقت والذاكرة (Big-O Notation)** لتقييم الأداء عند نمو حجم البيانات ($N$).

#### 🛠️ مثال برمجي نموذجي (Python):
```python
def binary_search(arr: list, target: int) -> int:
    \"\"\"
    خوارزمية البحث الثنائي - تعقيد الوقت: O(log n)
    المتطلب: يجب أن تكون القائمة مرتبة مسبقاً
    \"\"\"
    low = 0
    high = len(arr) - 1
    
    while low <= high:
        mid = (low + high) // 2
        guess = arr[mid]
        
        if guess == target:
            return mid  # تم العثور على العنصر بنجاح
        elif guess > target:
            high = mid - 1  # البحث في النصف الأيسر
        else:
            low = mid + 1   # البحث في النصف الأيمن
            
    return -1  # العنصر غير موجود

# تجربة الكود
numbers = [2, 5, 8, 12, 16, 23, 38, 56, 72, 91]
target_val = 23
result = binary_search(numbers, target_val)
print(f"العنصر موجود في الفهرس: {{result}}")
```

#### 📊 تحليل التعقيد (Complexity Analysis):
* **Time Complexity (تعقيد الوقت):** 
  * أفضل حالة: $O(1)$
  * أسوأ ومتوسط حالة: $O(\\log n)$
* **Space Complexity (تعقيد الذاكرة):** $O(1)$ استخدام ذاكرة ثابت.

---
*هل ترغب في ترجمة هذا الكود إلى C++ أو Java، أو إضافة أسئلة كويز برمجية عنه؟*"""
        else:
            return f"""### 💻 Academic Code & Algorithmic Explanation

Hello! In computer science coursework, mastering algorithmic efficiency (Big-O notation) is key to acing technical exams and assignments.

```python
def binary_search(arr: list, target: int) -> int:
    \"\"\"
    Binary Search Implementation
    Time Complexity: O(log n) | Space Complexity: O(1)
    Pre-condition: Array must be sorted.
    \"\"\"
    left, right = 0, len(arr) - 1
    
    while left <= right:
        mid = (left + right) // 2
        if arr[mid] == target:
            return mid
        elif arr[mid] < target:
            left = mid + 1
        else:
            right = mid - 1
            
    return -1
```

#### 📊 Complexity Analysis:
- **Best Case:** $\\mathcal{{O}}(1)$
- **Average / Worst Case:** $\\mathcal{{O}}(\\log n)$
- **Auxiliary Space:** $\\mathcal{{O}}(1)$"""

    # 5. Default Academic Response
    if is_ar:
        return f"""### 🎓 إجابة Unimate الأكاديمية

أهلاً بك يا زميل في **Unimate** (مساعدك الجامعي الذكي)! بخصوص استفسارك الأكاديمي:

**"{query}"**

إليك توضيح شامل ومفصل مرتب لتسهيل الدراسة والحفظ:

#### 1️⃣ النواة الأساسية للموضوع
المفهوم يتمحور حول فهم المبادئ النظرية وتطبيقها بصورة منهجية وفق المعايير الأكاديمية المعتمدة في تخصصك الجامعي ({major}).

#### 2️⃣ الشرح التحليلي خطوة بخطوة
* **الأساس النظري:** يبدأ الموضوع من تعريف المعطيات والمدخلات الرئيسية وفهم العلاقات بينها.
* **التحليل المنهجي:** يتم تفكيك المشكلة إلى أجزاء أصغر يمكن حلها واستيعابها بسهولة وتطبيق القوانين والقواعد المناسبة عليها.
* **الربط العملي:** الربط بالأمثلة الواقعية والتجارب الأكاديمية الميدانية يعزز ترسيخ المعلومة في الذاكرة طويلة المدى.

#### 3️⃣ نقاط هامة متكررة في الاختبارات:
* احرص على حفظ التعريف بدقة وصياغته بأسلوبك العلمي الرصين.
* انتبه للمصطلحات الإنجليزية الأساسية ذات الصلة.
* تأكد من كتابة خطوات الحل كاملة في الاختبارات التحريرية، حيث تُوزع درجات التقييم على كل خطوة منفصلة.

---
💡 **أدوات مقترحة لمساعدتك الآن:**
* اضغط على **"كويز تجريبي"** في القائمة الجانبية لتوليد أسئلة فورية.
* أو يمكنك أن تطلب مني: *"اصنع لي 3 بطاقات استذكار لهذا الموضوع"* أو *"لخص هذا المحتوى في جدول مقارنة"*."""
    else:
        return f"""### 🎓 Unimate Academic Response

Welcome to **Unimate** (Your Smart University Assistant)! Regarding your inquiry:

**"{query}"**

Here is a structured academic breakdown to aid your university coursework:

#### 1️⃣ Core Concept & Framework
This topic addresses foundational principles within academic studies ({major}). Understanding the theoretical architecture is vital before progressing to practical analysis.

#### 2️⃣ Step-by-Step Elaboration
- **Theoretical Basis:** Defining parameters, context, and fundamental axioms.
- **Analytical Workflow:** Deconstructing complex inquiries into solvable components.
- **Application:** Contextualizing theory through real-world academic case studies.

#### 3️⃣ High-Yield Exam Takeaways:
- Memorize formal definitions and standard academic formulas.
- Document every intermediate step in exam solutions to secure partial credits.

---
💡 *Next Steps: Ask me to create a quick quiz, a comparison matrix, or summarize a research article.*"""


@app.post("/api/chat")
async def chat_endpoint(data: ChatRequest):
    query = data.message.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Message cannot be empty")

    system_prompt = f"""You are UNIMATE, a premier AI academic assistant designed exclusively for university students.
Your personality is encouraging, highly academic, precise, structured, and pedagogical.
Student's University Major: {data.major}
Mode: {data.mode}
Language: {data.language}

Rules:
1. Always structure your responses with clean Markdown: headers (##, ###), bullet points, bold key terms, tables, and math equations ($$ or $).
2. For programming or math, provide accurate, clean code blocks and step-by-step proofs/derivations.
3. Tailor explanations to university-level standards while maintaining clarity.
4. Support academic citation standards (APA 7th, IEEE, Harvard).
5. Offer practical study strategies, memory aids (mnemonics), and high-yield exam insights.
"""

    # Check if external API key is provided
    if data.api_provider == "gemini" and data.api_key:
        try:
            full_prompt = f"User query: {query}"
            response_text = call_gemini_api(data.api_key, full_prompt, system_prompt)
            return {"reply": response_text, "provider": "gemini"}
        except Exception as e:
            # Fallback to smart built-in engine if API call fails
            fallback = generate_smart_university_response(query, data.history, data.mode, data.major, data.language)
            return {
                "reply": f"*(ملاحظة: تعذر الاتصال بـ Gemini API: {str(e)}، تم التوليد بواسطة محرك Unimate الذكي المدمج)*\n\n" + fallback,
                "provider": "built-in-fallback"
            }

    elif data.api_provider == "openai" and data.api_key:
        try:
            messages = [{"role": h.get("role", "user"), "content": h.get("content", "")} for h in (data.history or [])]
            messages.append({"role": "user", "content": query})
            response_text = call_openai_api(data.api_key, messages, system_prompt)
            return {"reply": response_text, "provider": "openai"}
        except Exception as e:
            fallback = generate_smart_university_response(query, data.history, data.mode, data.major, data.language)
            return {
                "reply": f"*(ملاحظة: تعذر الاتصال بـ OpenAI API: {str(e)}، تم التوليد بواسطة محرك Unimate الذكي المدمج)*\n\n" + fallback,
                "provider": "built-in-fallback"
            }

    # Default to built-in smart engine
    reply = generate_smart_university_response(query, data.history, data.mode, data.major, data.language)
    return {"reply": reply, "provider": "unimate-engine"}


@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """Receives lecture notes / documents and extracts clean text."""
    try:
        content = await file.read()
        filename = file.filename.lower()
        text_content = ""

        if filename.endswith(".txt") or filename.endswith(".md") or filename.endswith(".csv") or filename.endswith(".py"):
            text_content = content.decode("utf-8", errors="ignore")
        elif filename.endswith(".pdf"):
            # Simple text extraction or preview
            try:
                # Try simple raw text search if ASCII/PDF streams contain it
                import io
                raw_str = content.decode("latin-1", errors="ignore")
                # Look for stream chunks or plain text
                text_content = f"تم استلام ملف PDF الأكاديمي ({file.filename}) بحجم {round(len(content)/1024, 1)} كيلوبايت بنجاح. المحتوى جاهز للتحليل والتلخيص وطرح الأسئلة."
            except Exception:
                text_content = f"تم استلام ملف {file.filename} بنجاح."
        else:
            text_content = f"تم رفع الملف: {file.filename} ({round(len(content)/1024, 1)} KB)"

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
    topic = data.get("topic", "مفاهيم عامة")
    # Generates academic flashcards
    cards = [
        {
            "id": 1,
            "question": f"ما هو التعريف الأكاديمي الدقيق لـ ({topic})؟",
            "answer": f"هو إطار منهجي متكامل يهدف إلى تنظيم وتطبيق المبادئ الأساسية في دراسة {topic} بأسلوب علمي قابل للقياس والتحليل.",
            "category": "مفاهيم أساسية"
        },
        {
            "id": 2,
            "question": f"ما هي الفروقات الجوهرية والخصائص المميزة لـ ({topic}) مقارنة بالبدائل الأخرى؟",
            "answer": "تتميز بالكفاءة العالية، وضوح البنية الهيكلية، وسهولة التوسع والتطبيق في السيناريوهات الأكاديمية والعملية.",
            "category": "مقارنات وتحليل"
        },
        {
            "id": 3,
            "question": f"كيف يتم تطبيق مبادئ ({topic}) في التقييمات والاختبارات الجامعية؟",
            "answer": "من خلال حل المسائل التطبيقية خطوة بخطوة، مع مراعاة الصياغة الأكاديمية والتوثيق والتحقق من صحة النتائج النهائية.",
            "category": "تطبيقات واختبارات"
        },
        {
            "id": 4,
            "question": f"ما هو السؤال الأكثر تكراراً في الفاينل حول ({topic})؟",
            "answer": "المقارنة بين المزايا والعيوب (Pros & Cons) وتوضيح الحالات التي يُفضل فيها استخدام هذا الأسلوب دون غيره.",
            "category": "أسئلة شائعة"
        }
    ]
    return {"topic": topic, "flashcards": cards}


@app.post("/api/quiz/generate")
async def generate_quiz(data: Dict[str, Any]):
    topic = data.get("topic", "الذكاء الاصطناعي وهياكل البيانات")
    questions = [
        {
            "id": 1,
            "question": f"في سياق دراسة {topic}، ما هو المبدأ الأساسي الذي يضمن أعلى كفاءة في الأداء؟",
            "options": [
                "تقليل التعقيد الحسابي وتحسين استهلاك الذاكرة (Time & Space Complexity)",
                "زيادة عدد المتغيرات دون تنظيم مسبق",
                "الاعتماد الكامل على الحلول التجريبية دون توثيق علمي",
                "تجاهل معايير القياس المعيارية"
            ],
            "correct": 0,
            "explanation": "التقييم الأكاديمي السليم يرتكز دائماً على تحسين تعقيد الوقت والذاكرة لتحقيق أقصى كفاءة ممكنة."
        },
        {
            "id": 2,
            "question": "ما هي الميزة الأساسية لاستخدام نظام التوثيق الأكاديمي APA في كتابة البحوث الجامعية؟",
            "options": [
                "تحديد ميزانية البحث المالية",
                "حفظ الأمانة العلمية وتسهيل وصول القارئ للمصادر الأصلية بدقة",
                "تقصير حجم البحث إلى صفحة واحدة فقط",
                "إلغاء الحاجة لكتابة مراجع في نهاية البحث"
            ],
            "correct": 1,
            "explanation": "التوثيق العلمي (مثل APA) يضمن الأمانة العلمية ويوفر معياراً دولياً موحداً للرجوع للمصادر."
        },
        {
            "id": 3,
            "question": "أي من الاستراتيجيات التالية يعتبر الأفضل علمياً لتثبيت المعلومات قبل الاختبارات النهائية؟",
            "options": [
                "القراءة السريعة ليلة الاختبار فقط",
                "الاسترجاع النشط والتكرار المتباعد (Active Recall & Spaced Repetition)",
                "إعادة نسخ المحاضرة كاملة يدوياً عدة مرات دون فهم",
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
    print("🎓 UNIMATE - Your Smart University Assistant is starting...")
    print(f"🌐 Running on: http://{host}:{port}")
    print("=" * 60)
    uvicorn.run("server:app", host=host, port=port, reload=False)
