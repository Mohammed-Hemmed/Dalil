/**
 * UNIMATE - Front-end Application Controller
 * Handles Chat, History, Voice, Markdown, GPA, Pomodoro, Flashcards & Quiz
 */

// Global State
const state = {
  currentChatId: null,
  chats: {}, // { id: { title, messages: [{ role, content, timestamp }] } }
  major: 'علوم الحاسب وتقنية المعلومات',
  token: localStorage.getItem('unimate_token') || null,
  currentUser: null,
  language: 'ar',
  theme: 'light',
  attachedFiles: [],
  isGenerating: false,
  autoScrollEnabled: true,
  speechSynth: window.speechSynthesis || null,
  recognition: null,
  isRecording: false,
  studyPlan: [],
  passedCourses: []
};

// Pomodoro State
let pomoTimer = null;
let pomoSeconds = 25 * 60;
let pomoMode = 'work'; // work, short, long
let pomoRunning = false;

// Flashcards State
let currentDeck = [];
let currentCardIndex = 0;

// Quiz State
let currentQuiz = [];
let quizAnswers = {};

// Translations Dictionary
const i18n = {
  ar: {
    tagline: 'مساعدك الجامعي الذكي',
    new_chat: 'محادثة جديدة',
    uni_tools: 'أدوات الطالب الجامعي',
    tool_gpa: 'حاسبة المعدل (GPA)',
    tool_pomodoro: 'مؤقت بومودورو للمذاكرة',
    tool_flashcards: 'بطاقات الاستذكار (Flashcards)',
    tool_quiz: 'اختبار تجريبي (Quiz)',
    tool_prereq: 'محلل المتطلبات السابقة',
    recent_chats: 'المحادثات السابقة',
    no_recent_chats: 'لا توجد محادثات سابقة',
    guest_name: 'طالب جامعي',
    login_btn: 'تسجيل الدخول',
    chip_summarize: '/تلخيص',
    chip_explain: '/شرح',
    chip_quiz: '/كويز',
    chip_apa: '/توثيق_APA',
    chip_solve: '/حل_مسألة',
    dark_mode: 'الوضع الداكن',
    light_mode: 'الوضع الفاتح',
    clear_chat: 'مسح',
    export: 'تصدير',
    welcome_sub: 'مساعدك الجامعي الذكي • رفيقك في مسيرتك الأكاديمية نحو التفوق',
    card_1_title: 'تلخيص محاضرة أو نص',
    card_1_desc: 'استخراج الأفكار الجوهرية ونقاط التركيز المهمة للاختبارات.',
    card_2_title: 'شرح مبسط لمفهوم معقد',
    card_2_desc: 'تبسيط النظريات والقوانين بأمثلة واقعية ملموسة.',
    card_3_title: 'خطة مذاكرة للاختبارات',
    card_3_desc: 'جدول زمني ذكي لإدارة المواد وضغط الفاينل بكفاءة.',
    card_4_title: 'صياغة مراجع وبحوث APA',
    card_4_desc: 'توثيق علمي احترافي للأبحاث والواجبات الجامعية.',
    input_placeholder: 'اكتب سؤالك، واجبك، أو الصق محتوى المحاضرة هنا... (Enter للإرسال)',
    disclaimer: 'قد يخطئ Unimate أحياناً، احرص على مراجعة المصادر والمراجع الأكاديمية الرسمية المعتمدة من جامعتك.',
    copied: 'تم النسخ!',
    copy: 'نسخ',
    close_btn: 'إغلاق',
    gpa_modal_title: 'حاسبة المعدل الجامعي الذكية',
    gpa_modal_sub: 'حساب المعدل الفصلي والتراكمي مع تقدير مرتبة الشرف',
    gpa_scale_label: 'نظام السلم الأكاديمي:',
    gpa_scale_5: 'من 5.0 (نظام الجامعات السعودية)',
    gpa_scale_4: 'من 4.0 (النظام الدولي)',
    gpa_prev_label: 'المعدل التراكمي السابق (إن وجد):',
    gpa_prev_ph: 'مثلاً: 4.25',
    gpa_prev_credits_label: 'عدد الساعات المكتسبة السابقة:',
    gpa_prev_credits_ph: 'مثلاً: 60',
    gpa_col_name: 'اسم المقرر',
    gpa_col_credits: 'الساعات (Credits)',
    gpa_col_grade: 'الدرجة المتوقعة',
    gpa_col_action: 'إجراء',
    gpa_add_course: 'إضافة مقرر دراسي جديد',
    gpa_res_sem: 'المعدل الفصلي',
    gpa_res_cum: 'المعدل التراكمي الجديد',
    gpa_res_standing: 'التقدير الأكاديمي',
    gpa_calc_btn: 'احسب المعدل الآن',
    gpa_empty_hint: 'سجّل دخولك لتحميل مواد خطتك الدراسية تلقائياً، أو أضف مقرراً يدوياً.',
    prereq_modal_title: 'محلل المتطلبات السابقة للمواد',
    prereq_modal_sub: 'متابعة الخطة الدراسية واجتياز المواد ومعرفة المتاح للتسجيل',
    prereq_tab_plan: 'الخطة الدراسية والمتطلبات',
    prereq_tab_bert: 'تحليل نص المتطلب (BERT)',
    prereq_stat_total: 'إجمالي المواد:',
    prereq_stat_passed: 'المجتازة:',
    prereq_stat_available: 'المتاحة الآن:',
    prereq_input_ph: 'مثال: BIOL 200 أو Concurrent enrollment in PHYS 101',
    prereq_analyze_btn: 'تحليل',
    prereq_examples_label: 'أمثلة سريعة:'
  },
  en: {
    tagline: 'Your smart university assistant',
    new_chat: 'New Chat',
    uni_tools: 'University Tools',
    tool_gpa: 'GPA Calculator',
    tool_pomodoro: 'Study Pomodoro Timer',
    tool_flashcards: 'Flashcards',
    tool_quiz: 'Practice Quiz',
    tool_prereq: 'Prerequisites Analyzer',
    recent_chats: 'Recent Chats',
    no_recent_chats: 'No recent chats',
    guest_name: 'University Student',
    login_btn: 'Login',
    chip_summarize: '/summarize',
    chip_explain: '/explain',
    chip_quiz: '/quiz',
    chip_apa: '/APA_cite',
    chip_solve: '/solve',
    dark_mode: 'Dark Mode',
    light_mode: 'Light Mode',
    clear_chat: 'Clear',
    export: 'Export',
    welcome_sub: 'Your smart university assistant • Your companion on the road to academic excellence',
    card_1_title: 'Summarize Lecture or Notes',
    card_1_desc: 'Extract key concepts, definitions, and high-yield exam takeaways.',
    card_2_title: 'Explain Complex Concept',
    card_2_desc: 'Break down theories and formulas into intuitive step-by-step logic.',
    card_3_title: 'Finals Study Plan',
    card_3_desc: 'Intelligent schedule based on active recall and spaced repetition.',
    card_4_title: 'APA 7th Research Citations',
    card_4_desc: 'Accurate formatting for academic bibliographies and in-text cites.',
    input_placeholder: 'Ask a question, paste lecture slides, or describe your assignment... (Enter to send)',
    disclaimer: 'Unimate may produce errors. Always verify with official course syllabi and scholarly textbooks.',
    copied: 'Copied!',
    copy: 'Copy',
    close_btn: 'Close',
    gpa_modal_title: 'Smart University GPA Calculator',
    gpa_modal_sub: 'Calculate semester & cumulative GPA with academic standing',
    gpa_scale_label: 'GPA Scale:',
    gpa_scale_5: '5.0 Scale (Saudi Universities)',
    gpa_scale_4: '4.0 Scale (International)',
    gpa_prev_label: 'Previous Cumulative GPA (optional):',
    gpa_prev_ph: 'e.g. 4.25',
    gpa_prev_credits_label: 'Previous Earned Credits:',
    gpa_prev_credits_ph: 'e.g. 60',
    gpa_col_name: 'Course Name',
    gpa_col_credits: 'Credits',
    gpa_col_grade: 'Expected Grade',
    gpa_col_action: 'Action',
    gpa_add_course: 'Add New Course',
    gpa_res_sem: 'Semester GPA',
    gpa_res_cum: 'New Cumulative GPA',
    gpa_res_standing: 'Academic Standing',
    gpa_calc_btn: 'Calculate GPA Now',
    gpa_empty_hint: 'Log in to automatically load your study plan courses, or add a course manually.',
    prereq_modal_title: 'Prerequisites Analyzer',
    prereq_modal_sub: 'Track your study plan, mark passed courses, and check course eligibility',
    prereq_tab_plan: 'Study Plan & Prerequisites',
    prereq_tab_bert: 'Text Analyzer (BERT)',
    prereq_stat_total: 'Total Courses:',
    prereq_stat_passed: 'Passed:',
    prereq_stat_available: 'Available Now:',
    prereq_input_ph: 'e.g. BIOL 200 or Concurrent enrollment in PHYS 101',
    prereq_analyze_btn: 'Analyze',
    prereq_examples_label: 'Quick examples:'
  }
};

/* ===================================================================
   INITIALIZATION
   =================================================================== */
document.addEventListener('DOMContentLoaded', () => {
  loadStoredPreferences();
  initChatHistory();
  initMarkedRenderer();
  initSpeechRecognition();
  setupSidebarEventListeners();
  setupChatScrollListener();
  setupChatPasteListener();
  clearGpaCourses();

  // Populate first flashcard deck
  requestFlashcards("أساسيات التخصص الجامعي");
});

async function loadStoredPreferences() {
  const savedTheme = localStorage.getItem('unimate_theme') || 'light';
  setTheme(savedTheme);

  const browserDefaultLang = (navigator.language || navigator.userLanguage || '').toLowerCase().startsWith('en') ? 'en' : 'ar';
  const savedLang = localStorage.getItem('unimate_lang') || browserDefaultLang;
  setLanguage(savedLang);

  const savedMajor = localStorage.getItem('unimate_major') || 'علوم الحاسب وتقنية المعلومات';
  setMajor(savedMajor);

  // Check SQL authentication
  if (state.token) {
    try {
      const res = await fetch('/api/auth/me', {
        headers: { 'Authorization': `Bearer ${state.token}` }
      });
      if (res.ok) {
        const data = await res.json();
        if (data.user) {
          updateAuthUI(data.user);
          return;
        }
      } else {
        // Token expired or invalid
        localStorage.removeItem('unimate_token');
        state.token = null;
      }
    } catch (e) {
      console.warn('Could not verify session with SQL backend', e);
    }
  }

  // Guest / unauthenticated fallback
  updateAuthUI(null);
}

function setMajor(major) {
  state.major = major;
  localStorage.setItem('unimate_major', major);

  const navMajorVal = document.getElementById('nav-major-value');
  if (navMajorVal) navMajorVal.textContent = major;

  const settingSelect = document.getElementById('setting-major');
  if (settingSelect) settingSelect.value = major;
}

function initMarkedRenderer() {
  if (window.marked) {
    marked.setOptions({
      highlight: function (code, lang) {
        if (window.hljs) {
          const language = hljs.getLanguage(lang) ? lang : 'plaintext';
          return hljs.highlight(code, { language }).value;
        }
        return code;
      },
      breaks: true,
      gfm: true
    });
  }
}

/* ===================================================================
   CHAT MANAGEMENT
   =================================================================== */
function initChatHistory() {
  const stored = localStorage.getItem('unimate_chats');
  if (stored) {
    try {
      state.chats = JSON.parse(stored);
    } catch (e) {
      state.chats = {};
    }
  }

  const chatIds = Object.keys(state.chats);
  if (chatIds.length > 0) {
    // Load most recent
    loadChat(chatIds[chatIds.length - 1]);
  } else {
    resetToHome();
  }

  renderChatHistoryList();
}

function saveChatsToStorage() {
  localStorage.setItem('unimate_chats', JSON.stringify(state.chats));
  renderChatHistoryList();
}

function resetToHome() {
  state.currentChatId = null;
  const welcome = document.getElementById('welcome-screen');
  const stream = document.getElementById('messages-stream');
  if (welcome) welcome.style.display = 'block';
  if (stream) stream.innerHTML = '';
  document.querySelectorAll('.chat-history-item').forEach(el => el.classList.remove('active'));
}

function createNewChat(initialMessage = '') {
  const newId = 'chat_' + Date.now();
  const title = initialMessage ? initialMessage.slice(0, 30) + '...' : (state.language === 'ar' ? 'محادثة جامعية جديدة' : 'New Study Session');

  state.chats[newId] = {
    id: newId,
    title: title,
    mode: state.activeMode,
    createdAt: new Date().toISOString(),
    messages: []
  };

  state.currentChatId = newId;
  saveChatsToStorage();
  loadChat(newId);
  return newId;
}

function loadChat(chatId) {
  if (!state.chats[chatId]) return;
  state.currentChatId = chatId;

  const chat = state.chats[chatId];
  const welcome = document.getElementById('welcome-screen');
  const stream = document.getElementById('messages-stream');

  if (chat.messages && chat.messages.length > 0) {
    if (welcome) welcome.style.display = 'none';
    if (stream) {
      stream.innerHTML = '';
      chat.messages.forEach(msg => appendMessageToDOM(msg.role, msg.content, false));
      scrollToBottom();
    }
  } else {
    if (welcome) welcome.style.display = 'block';
    if (stream) stream.innerHTML = '';
  }

  renderChatHistoryList();
}

function renderChatHistoryList() {
  const listEl = document.getElementById('chat-history-list');
  if (!listEl) return;

  listEl.innerHTML = '';
  const chatIds = Object.keys(state.chats).reverse();

  if (chatIds.length === 0) {
    listEl.innerHTML = `<div style="padding: 10px; font-size: 0.8rem; color: var(--text-muted); text-align: center;">${i18n[state.language]?.no_recent_chats || 'لا توجد محادثات سابقة'}</div>`;
    return;
  }

  chatIds.forEach(id => {
    const chat = state.chats[id];
    const item = document.createElement('div');
    item.className = 'chat-history-item' + (id === state.currentChatId ? ' active' : '');
    item.onclick = (e) => {
      if (e.target.closest('.delete-chat-btn')) return;
      loadChat(id);
      if (window.innerWidth <= 768) closeSidebar();
    };

    item.innerHTML = `
      <i class="fa-regular fa-message" style="font-size: 0.85rem;"></i>
      <span class="chat-title-text">${escapeHtml(chat.title)}</span>
      <button class="delete-chat-btn" onclick="deleteChat('${id}', event)" title="حذف المحادثة">
        <i class="fa-solid fa-trash-can"></i>
      </button>
    `;
    listEl.appendChild(item);
  });
}

function showDeleteConfirmModal() {
  return new Promise((resolve) => {
    const modal = document.getElementById('confirm-delete-modal');
    const titleEl = document.getElementById('confirm-delete-title');
    const descEl = document.getElementById('confirm-delete-desc');
    const cancelBtn = document.getElementById('confirm-delete-cancel-btn');
    const okBtn = document.getElementById('confirm-delete-ok-btn');
    const okText = document.getElementById('confirm-delete-ok-text');

    if (!modal || !cancelBtn || !okBtn) {
      resolve(true);
      return;
    }

    const isAr = state.language === 'ar';
    if (titleEl) titleEl.textContent = isAr ? 'تأكيد حذف المحادثة' : 'Delete Conversation';
    if (descEl) descEl.textContent = isAr
      ? 'هل أنت متأكد من حذف هذه المحادثة؟ سيتم حذفها نهائياً من المحادثات المحفوظة.'
      : 'Are you sure you want to delete this conversation? It will be permanently removed from saved chats.';
    cancelBtn.textContent = isAr ? 'إلغاء' : 'Cancel';
    if (okText) okText.textContent = isAr ? 'حذف' : 'Delete';

    const cleanup = (result) => {
      modal.classList.remove('open');
      cancelBtn.onclick = null;
      okBtn.onclick = null;
      modal.onclick = null;
      resolve(result);
    };

    cancelBtn.onclick = () => cleanup(false);
    okBtn.onclick = () => cleanup(true);
    modal.onclick = (e) => {
      if (e.target === modal) cleanup(false);
    };

    modal.classList.add('open');
  });
}

async function deleteChat(id, event) {
  if (event) event.stopPropagation();
  if (!state.chats[id]) return;

  const confirmed = await showDeleteConfirmModal();
  if (!confirmed) return;

  delete state.chats[id];
  saveChatsToStorage();
  if (state.currentChatId === id) {
    const remaining = Object.keys(state.chats);
    if (remaining.length > 0) {
      loadChat(remaining[remaining.length - 1]);
    } else {
      resetToHome();
    }
  }
  showToast(state.language === 'ar' ? 'تم حذف المحادثة بنجاح.' : 'Conversation deleted successfully.', 'info');
}

async function clearCurrentChat() {
  if (!state.currentChatId || !state.chats[state.currentChatId]) {
    showToast(state.language === 'ar' ? 'لا توجد محادثة نشطة لحذفها.' : 'No active conversation to delete.', 'info');
    return;
  }

  const confirmed = await showDeleteConfirmModal();
  if (!confirmed) return;

  const idToDelete = state.currentChatId;
  delete state.chats[idToDelete];
  saveChatsToStorage();
  const remaining = Object.keys(state.chats);
  if (remaining.length > 0) {
    loadChat(remaining[remaining.length - 1]);
  } else {
    resetToHome();
  }
  showToast(state.language === 'ar' ? 'تم حذف المحادثة بنجاح.' : 'Conversation deleted successfully.', 'info');
}

function exportChatMarkdown() {
  if (!state.currentChatId || !state.chats[state.currentChatId]) {
    showToast(state.language === 'ar' ? 'لا توجد محادثة نشطة لتصديرها.' : 'No active chat to export.', 'info');
    return;
  }
  const chat = state.chats[state.currentChatId];
  let md = `# UNIMATE Study Notes - ${chat.title}\nDate: ${new Date().toLocaleDateString()}\nMajor: ${state.major}\n\n---\n\n`;
  chat.messages.forEach(m => {
    const sender = m.role === 'user' ? '🧑‍🎓 الطالب (Student)' : '🎓 UNIMATE Assistant';
    md += `### ${sender}\n\n${m.content}\n\n---\n\n`;
  });

  const blob = new Blob([md], { type: 'text/markdown;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `Unimate_${chat.title.replace(/[^a-zA-Z0-9\u0600-\u06FF]/g, '_').slice(0, 20)}.md`;
  a.click();
  URL.revokeObjectURL(url);
}

/* ===================================================================
   SENDING & RENDERING MESSAGES
   =================================================================== */
async function handleSendMessage() {
  if (state.isGenerating) return;

  const inputEl = document.getElementById('user-input');
  const text = inputEl.value.trim();

  // Build the visible message (what the user sees in the chat bubble)
  let displayText = text;
  let attachedFilenames = [];
  let attachedSources = [];

  if (state.attachedFiles && state.attachedFiles.length > 0) {
    const badges = state.attachedFiles.map(f => {
      attachedFilenames.push(f.filename);
      attachedSources.push(f.stored_path || f.filename);
      const sizeKb = f.size ? (f.size / 1024).toFixed(1) : '?';
      return `📎 ${f.filename} (${sizeKb} KB)`;
    }).join('\n');

    if (text) {
      displayText = `${badges}\n\n${text}`;
    } else {
      displayText = badges;
    }
  }

  if (!displayText) return;

  // The actual query the AI will answer (plain text only, no OCR dump)
  const joinedNames = attachedFilenames.join(', ');
  const aiQuery = text
    || (joinedNames
        ? `الملفات المرفقة: ${joinedNames} — لخّص محتوى الملفات واشرح أهم النقاط.`
        : '');

  // Ensure an active chat session exists
  if (!state.currentChatId) {
    createNewChat(text || (joinedNames || ''));
  } else if (state.chats[state.currentChatId].messages.length === 0) {
    state.chats[state.currentChatId].title = (text || joinedNames || '').slice(0, 30);
  }

  // Clear input UI
  inputEl.value = '';
  inputEl.style.height = 'auto';
  clearAttachment();

  const welcome = document.getElementById('welcome-screen');
  if (welcome) welcome.style.display = 'none';

  // Add User Message (display version — no OCR content)
  state.autoScrollEnabled = true;
  const userMsg = { role: 'user', content: displayText, timestamp: Date.now() };
  state.chats[state.currentChatId].messages.push(userMsg);
  appendMessageToDOM('user', displayText);
  scrollToBottom(true);
  saveChatsToStorage();

  // Show Typing Indicator
  const typingEl = showTypingIndicator();
  state.isGenerating = true;
  toggleSendButtonState(true);

  try {
    // Build a clean history of previous turns (exclude the just-pushed current user message)
    const allMessages = state.chats[state.currentChatId].messages || [];
    const cleanHistory = allMessages
      .slice(0, -1)
      .slice(-8)
      .map(m => ({ role: m.role, content: m.content }));

    const payload = {
      message: aiQuery,
      history: cleanHistory,
      major: state.major,
      language: state.language,
      session_id: state.currentChatId || 'default',
      use_rag: true,
      ...(attachedSources.length > 0 ? { source_filter: attachedSources } : {})
    };

    const response = await fetch('/api/chat', {
      method: 'POST',
      headers: { 
        'Content-Type': 'application/json',
        ...(state.token ? { 'Authorization': `Bearer ${state.token}` } : {})
      },
      body: JSON.stringify(payload)
    });

    if (!response.ok) {
      throw new Error(`Server returned ${response.status}`);
    }

    const data = await response.json();
    let replyText = data.reply || 'عذراً، لم أتمكن من الرد. يرجى المحاولة مرة أخرى.';
    if (Array.isArray(data.citations) && data.citations.length > 0) {
      const heading = state.language === 'ar' ? '📚 المصادر:' : '📚 Sources:';
      replyText += `\n\n---\n**${heading}**\n` + data.citations.map(c => `- ${c}`).join('\n');
    }

    // Remove typing indicator and typewriter effect
    typingEl.remove();
    await appendStreamingMessage(replyText);

    // Save Assistant Message
    const assistantMsg = { role: 'assistant', content: replyText, timestamp: Date.now() };
    state.chats[state.currentChatId].messages.push(assistantMsg);
    saveChatsToStorage();

  } catch (err) {
    typingEl.remove();
    const errorMsg = state.language === 'ar' 
      ? `⚠️ حدث خطأ أثناء معالجة الطلب: ${err.message}` 
      : `⚠️ An error occurred: ${err.message}`;
    appendMessageToDOM('assistant', errorMsg);
  } finally {
    state.isGenerating = false;
    toggleSendButtonState(false);
    scrollToBottom();
  }
}

function sendQuickPrompt(promptText) {
  const inputEl = document.getElementById('user-input');
  if (inputEl) {
    inputEl.value = promptText;
    autoResizeTextarea(inputEl);
    handleSendMessage();
  }
}

function insertPromptPrefix(prefix) {
  const inputEl = document.getElementById('user-input');
  if (inputEl) {
    inputEl.value = prefix + inputEl.value;
    inputEl.focus();
    autoResizeTextarea(inputEl);
  }
}

function appendMessageToDOM(role, content, animate = true) {
  const stream = document.getElementById('messages-stream');
  if (!stream) return;

  const welcome = document.getElementById('welcome-screen');
  if (welcome) welcome.style.display = 'none';

  const row = document.createElement('div');
  row.className = `message-row ${role === 'user' ? 'user-row' : 'assistant-row'}`;

  const avatar = document.createElement('div');
  avatar.className = `message-avatar ${role === 'user' ? 'user-avatar-badge' : 'assistant-avatar-badge'}`;
  if (role === 'user') {
    avatar.innerHTML = `<i class="fa-solid fa-graduation-cap"></i>`;
  } else {
    avatar.innerHTML = `<img src="/assets/Dalil_logo.png" alt="Unimate Avatar">`;
  }

  const body = document.createElement('div');
  body.className = 'message-body';

  const bubble = document.createElement('div');
  bubble.className = 'message-bubble';
  bubble.innerHTML = renderMarkdown(content);

  body.appendChild(bubble);

  // If assistant, attach action toolbar (Copy, Speak, Regenerate)
  if (role === 'assistant') {
    const toolbar = document.createElement('div');
    toolbar.className = 'message-actions-toolbar';
    toolbar.innerHTML = `
      <button class="action-icon-btn copy-btn" onclick="copyMessageText(this)" title="نسخ">
        <i class="fa-regular fa-copy"></i> <span>نسخ</span>
      </button>
      <button class="action-icon-btn speak-btn" onclick="speakMessageText(this)" title="قراءة صوتية">
        <i class="fa-solid fa-volume-high"></i> <span>استماع</span>
      </button>
    `;
    body.appendChild(toolbar);
  }

  row.appendChild(avatar);
  row.appendChild(body);
  stream.appendChild(row);

  // Render math formulas
  if (window.renderMathInElement) {
    renderMathInElement(bubble, {
      delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '$', right: '$', display: false }
      ],
      throwOnError: false
    });
  }

  if (animate) scrollToBottom();
  return bubble;
}

async function appendStreamingMessage(fullText) {
  const bubble = appendMessageToDOM('assistant', '');
  const words = fullText.split(' ');
  let current = '';

  for (let i = 0; i < words.length; i++) {
    current += (i === 0 ? '' : ' ') + words[i];
    bubble.innerHTML = renderMarkdown(current);
    scrollToBottom();
    // Micro delay to simulate smooth natural streaming
    await new Promise(r => setTimeout(r, 15));
  }

  // Final math render
  if (window.renderMathInElement) {
    renderMathInElement(bubble, {
      delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '$', right: '$', display: false }
      ],
      throwOnError: false
    });
  }
}

function showTypingIndicator() {
  const stream = document.getElementById('messages-stream');
  const row = document.createElement('div');
  row.className = 'message-row assistant-row typing-indicator-row';
  row.innerHTML = `
    <div class="message-avatar assistant-avatar-badge">
      <img src="/assets/Dalil_logo.png" alt="Unimate">
    </div>
    <div class="message-body">
      <div class="typing-loader-wrap">
        <div class="loader"></div>
      </div>
    </div>
  `;
  stream.appendChild(row);
  scrollToBottom();
  return row;
}

function renderMarkdown(text) {
  if (window.marked) {
    return marked.parse(text);
  }
  return escapeHtml(text).replace(/\n/g, '<br>');
}

function setupChatScrollListener() {
  const container = document.getElementById('chat-container');
  if (!container) return;

  container.addEventListener('scroll', () => {
    const distanceFromBottom = container.scrollHeight - container.scrollTop - container.clientHeight;
    // If user scrolls up more than 60px away from bottom, pause auto-scroll
    if (distanceFromBottom > 60) {
      state.autoScrollEnabled = false;
    } else if (distanceFromBottom <= 30) {
      state.autoScrollEnabled = true;
    }
  }, { passive: true });
}

function scrollToBottom(force = false) {
  const container = document.getElementById('chat-container');
  if (!container) return;
  if (force) {
    state.autoScrollEnabled = true;
    container.scrollTop = container.scrollHeight;
  } else if (state.autoScrollEnabled) {
    container.scrollTop = container.scrollHeight;
  }
}

function toggleSendButtonState(isBusy) {
  const btn = document.getElementById('send-btn');
  if (!btn) return;
  if (isBusy) {
    btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i>`;
    btn.disabled = true;
  } else {
    btn.innerHTML = `<i class="fa-solid fa-arrow-up"></i>`;
    btn.disabled = false;
  }
}

/* ===================================================================
   TEXTAREA, SHORTCUTS & VOICE
   =================================================================== */
function autoResizeTextarea(textarea) {
  textarea.style.height = 'auto';
  textarea.style.height = Math.min(textarea.scrollHeight, 180) + 'px';
}

function handleTextareaKeydown(event) {
  if (event.key === 'Enter' && !event.shiftKey) {
    event.preventDefault();
    handleSendMessage();
  }
}

function copyMessageText(btn) {
  const bubble = btn.closest('.message-body').querySelector('.message-bubble');
  if (!bubble) return;

  const text = bubble.innerText;
  navigator.clipboard.writeText(text).then(() => {
    const span = btn.querySelector('span');
    const oldText = span.textContent;
    span.textContent = state.language === 'ar' ? 'تم النسخ!' : 'Copied!';
    btn.style.color = 'var(--accent-gpa)';
    setTimeout(() => {
      span.textContent = oldText;
      btn.style.color = '';
    }, 2000);
  });
}

function speakMessageText(btn) {
  if (!state.speechSynth) {
    showToast('ميزة القراءة الصوتية غير مدعومة في هذا المتصفح.', 'info');
    return;
  }

  if (state.speechSynth.speaking) {
    state.speechSynth.cancel();
    btn.style.color = '';
    return;
  }

  const bubble = btn.closest('.message-body').querySelector('.message-bubble');
  const text = bubble.innerText;

  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = state.language === 'ar' ? 'ar-SA' : 'en-US';
  utterance.rate = 1.0;

  btn.style.color = 'var(--brand-teal)';
  utterance.onend = () => { btn.style.color = ''; };
  utterance.onerror = () => { btn.style.color = ''; };

  state.speechSynth.speak(utterance);
}

function initSpeechRecognition() {
  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (SpeechRecognition) {
    state.recognition = new SpeechRecognition();
    state.recognition.continuous = false;
    state.recognition.interimResults = false;
    state.recognition.lang = state.language === 'ar' ? 'ar-SA' : 'en-US';

    state.recognition.onresult = (event) => {
      const transcript = event.results[0][0].transcript;
      const inputEl = document.getElementById('user-input');
      if (inputEl) {
        inputEl.value += (inputEl.value ? ' ' : '') + transcript;
        autoResizeTextarea(inputEl);
      }
    };

    state.recognition.onend = () => {
      state.isRecording = false;
      const micBtn = document.getElementById('mic-btn');
      if (micBtn) micBtn.classList.remove('active');
      const voiceCb = document.getElementById('input-voice');
      if (voiceCb) voiceCb.checked = false;
    };
  }
}

function handleVoiceCheckboxToggle(checkbox) {
  if (!state.recognition) {
    if (checkbox) checkbox.checked = false;
    showToast(state.language === 'ar' ? 'الإدخال الصوتي غير مدعوم في متصفحك الحالي.' : 'Voice recognition not supported in this browser.', 'info');
    return;
  }
  toggleVoiceDictation();
}

function toggleVoiceDictation() {
  if (!state.recognition) {
    showToast(state.language === 'ar' ? 'الإدخال الصوتي غير مدعوم في متصفحك الحالي.' : 'Voice recognition not supported in this browser.', 'info');
    return;
  }

  const micBtn = document.getElementById('mic-btn');
  if (state.isRecording) {
    state.recognition.stop();
  } else {
    state.recognition.lang = state.language === 'ar' ? 'ar-SA' : 'en-US';
    state.recognition.start();
    state.isRecording = true;
    if (micBtn) micBtn.classList.add('active');
  }
}

/* ===================================================================
   FILE, IMAGE & CAMERA UPLOAD HANDLER
   =================================================================== */
let activeCameraStream = null;

async function openCameraPicker() {
  const isMobile = /Mobi|Android|iPhone|iPad|iPod/i.test(navigator.userAgent);
  const cameraInput = document.getElementById('camera-upload-input');

  // On mobile devices, trigger the native camera directly via capture="environment"
  if (isMobile || !navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    if (cameraInput) cameraInput.click();
    return;
  }

  // On desktop, try opening live webcam modal directly
  const videoEl = document.getElementById('camera-preview-video');
  try {
    activeCameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: 'environment' },
      audio: false
    });
    if (videoEl) videoEl.srcObject = activeCameraStream;
    openModal('camera-modal');
  } catch (err) {
    // Fallback to file input if camera permission denied or no webcam available
    if (cameraInput) cameraInput.click();
  }
}

function closeCameraModal() {
  if (activeCameraStream) {
    activeCameraStream.getTracks().forEach(track => track.stop());
    activeCameraStream = null;
  }
  const videoEl = document.getElementById('camera-preview-video');
  if (videoEl) videoEl.srcObject = null;
  closeModal('camera-modal');
}

function captureCameraPhoto() {
  const videoEl = document.getElementById('camera-preview-video');
  if (!videoEl || !videoEl.videoWidth) return;

  const canvas = document.createElement('canvas');
  canvas.width = videoEl.videoWidth;
  canvas.height = videoEl.videoHeight;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);

  canvas.toBlob(async (blob) => {
    closeCameraModal();
    if (!blob) return;
    const filename = `camera_${Date.now()}.jpg`;
    const file = new File([blob], filename, { type: 'image/jpeg' });
    await uploadFileObject(file);
  }, 'image/jpeg', 0.92);
}

async function handleFileUpload(event) {
  const files = Array.from(event.target.files || []);
  if (files.length === 0) return;

  try {
    await uploadMultipleFiles(files);
  } finally {
    event.target.value = '';
  }
}

async function uploadMultipleFiles(files) {
  const list = Array.from(files || []).filter(Boolean);
  if (list.length === 0) return;

  if (list.length > 1) {
    showToast(
      state.language === 'ar'
        ? `⏳ جاري رفع ومعالجة ${list.length} ملفات...`
        : `⏳ Uploading and processing ${list.length} files...`,
      'info',
      2500
    );
  }

  await Promise.allSettled(list.map(file => uploadFileObject(file)));
}

function setupChatPasteListener() {
  const handlePaste = async (e) => {
    const clipboard = e.clipboardData || window.clipboardData;
    if (!clipboard) return;

    const pastedFiles = [];
    if (clipboard.files && clipboard.files.length > 0) {
      pastedFiles.push(...Array.from(clipboard.files));
    } else if (clipboard.items && clipboard.items.length > 0) {
      for (const item of clipboard.items) {
        if (item.kind === 'file') {
          const f = item.getAsFile();
          if (f) pastedFiles.push(f);
        }
      }
    }

    if (pastedFiles.length === 0) return;

    e.preventDefault();
    // Give unnamed pasted screenshots a clean timestamped filename
    const normalizedFiles = pastedFiles.map((f, idx) => {
      if (!f.name || f.name === 'image.png') {
        const ext = (f.type && f.type.split('/')[1]) || 'png';
        return new File([f], `pasted_${Date.now()}_${idx + 1}.${ext}`, { type: f.type || 'image/png' });
      }
      return f;
    });
    await uploadMultipleFiles(normalizedFiles);
  };

  const inputEl = document.getElementById('user-input');
  if (inputEl) {
    inputEl.addEventListener('paste', handlePaste);
  }

  // Also allow pasting files/images anywhere on the chat screen when no modal is open
  document.addEventListener('paste', (e) => {
    if (inputEl && e.target === inputEl) return;
    if (document.querySelector('.modal-overlay.open')) return;
    const tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
    if (tag === 'input' || tag === 'textarea') return;
    handlePaste(e);
  });
}

async function uploadFileObject(file) {
  const formData = new FormData();
  formData.append('file', file);

  // Show a loading toast while the file is being processed
  showToast(state.language === 'ar'
    ? `⏳ جاري معالجة ${file.name} ...`
    : `⏳ Processing ${file.name} ...`, 'info', 2000);

  try {
    const response = await fetch('/api/upload', {
      method: 'POST',
      body: formData
    });

    if (!response.ok) throw new Error('فشل رفع الملف');

    const result = await response.json();
    const ext = (result.filename.split('.').pop() || '').toLowerCase();
    const isImage = (file.type && file.type.startsWith('image/')) || ['png', 'jpg', 'jpeg', 'webp', 'bmp', 'gif', 'tif', 'tiff'].includes(ext);
    const objectUrl = isImage ? URL.createObjectURL(file) : null;

    state.attachedFiles.push({
      filename: result.filename,
      stored_path: result.stored_path,
      size: result.size,
      chunks_indexed: result.chunks_indexed,
      ocr_used: result.ocr_used,
      ocr_engine: result.ocr_engine,
      extracted_chars: result.extracted_chars,
      warnings: result.warnings || [],
      isImage,
      ext,
      objectUrl
    });

    renderAttachmentBar();

    // Success notification
    if (result.chunks_indexed > 0) {
      showToast(state.language === 'ar'
        ? `✅ تمت معالجة ${result.filename} — ${result.chunks_indexed} أجزاء مفهرسة`
        : `✅ ${result.filename} processed — ${result.chunks_indexed} chunks indexed`, 'success', 3500);
    }

    // Show warnings if any
    if (result.warnings && result.warnings.length > 0) {
      result.warnings.forEach(w => showToast(`⚠️ ${w}`, 'info', 5000));
    }
  } catch (err) {
    showToast(`خطأ أثناء رفع الملف: ${err.message}`, 'error');
    throw err;
  }
}

function renderAttachmentBar() {
  const previewBar = document.getElementById('attachment-preview-bar');
  if (!previewBar) return;

  if (!state.attachedFiles || state.attachedFiles.length === 0) {
    previewBar.style.display = 'none';
    previewBar.innerHTML = '';
    return;
  }

  previewBar.innerHTML = state.attachedFiles.map((item, idx) => {
    let thumbHtml = '';
    if (item.isImage && item.objectUrl) {
      thumbHtml = `<div class="attachment-thumb is-image"><img src="${item.objectUrl}" alt="${escapeHtml(item.filename)}"></div>`;
    } else {
      let iconClass = 'fa-solid fa-file-lines';
      let typeClass = 'type-doc';
      if (item.ext === 'pdf') { iconClass = 'fa-solid fa-file-pdf'; typeClass = 'type-pdf'; }
      else if (['doc', 'docx'].includes(item.ext)) { iconClass = 'fa-solid fa-file-word'; typeClass = 'type-word'; }
      else if (['csv', 'xls', 'xlsx'].includes(item.ext)) { iconClass = 'fa-solid fa-file-excel'; typeClass = 'type-sheet'; }
      else if (['py', 'json', 'md', 'txt'].includes(item.ext)) { iconClass = 'fa-solid fa-file-code'; typeClass = 'type-code'; }
      thumbHtml = `<div class="attachment-thumb ${typeClass}"><i class="${iconClass}"></i></div>`;
    }

    const sizeKb = item.size >= 1024 * 1024
      ? `${(item.size / (1024 * 1024)).toFixed(2)} MB`
      : `${(item.size / 1024).toFixed(1)} KB`;
    const pills = [`<span class="att-pill att-size">${sizeKb}</span>`];
    if (item.ocr_used) {
      pills.push(`<span class="att-pill att-ocr"><i class="fa-solid fa-magnifying-glass"></i> OCR</span>`);
    }
    if (typeof item.chunks_indexed === 'number' && item.chunks_indexed > 0) {
      const chunksLabel = state.language === 'en' ? `${item.chunks_indexed} chunks` : `${item.chunks_indexed} أجزاء`;
      pills.push(`<span class="att-pill att-rag"><i class="fa-solid fa-book-open"></i> ${chunksLabel}</span>`);
    }

    return `
      <div class="attachment-badge">
        ${thumbHtml}
        <div class="attachment-info">
          <span class="attachment-name">${escapeHtml(item.filename)}</span>
          <div class="attachment-meta">${pills.join('')}</div>
        </div>
        <button type="button" class="remove-attachment-btn" onclick="removeAttachment(${idx})" title="إزالة الملف" aria-label="إزالة الملف">
          <i class="fa-solid fa-xmark"></i>
        </button>
      </div>
    `;
  }).join('');

  previewBar.style.display = 'flex';
}

function removeAttachment(index) {
  if (!state.attachedFiles || index < 0 || index >= state.attachedFiles.length) return;
  const [removed] = state.attachedFiles.splice(index, 1);
  if (removed && removed.objectUrl) {
    URL.revokeObjectURL(removed.objectUrl);
  }
  renderAttachmentBar();
}

function clearAttachment() {
  if (state.attachedFiles) {
    state.attachedFiles.forEach(item => {
      if (item && item.objectUrl) URL.revokeObjectURL(item.objectUrl);
    });
  }
  state.attachedFiles = [];
  renderAttachmentBar();
  ['file-upload-input', 'image-upload-input', 'camera-upload-input'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.value = '';
  });
}

/* ===================================================================
   SIDEBAR & MODEL SELECTOR
   =================================================================== */
function setupSidebarEventListeners() {
  const toggleBtn = document.getElementById('sidebar-toggle');
  const closeBtn = document.getElementById('sidebar-close');
  const backdrop = document.getElementById('sidebar-backdrop');
  const newChatBtn = document.getElementById('new-chat-btn');
  const modelSelectorBtn = document.getElementById('model-selector-btn');
  const themeToggleInput = document.getElementById('themeToggle');
  const langToggleBtn = document.getElementById('lang-toggle-btn');

  if (toggleBtn) toggleBtn.onclick = toggleSidebar;
  if (closeBtn) closeBtn.onclick = closeSidebar;
  if (backdrop) backdrop.onclick = closeSidebar;
  if (newChatBtn) newChatBtn.onclick = () => { createNewChat(); if (window.innerWidth <= 768) closeSidebar(); };

  if (modelSelectorBtn) {
    modelSelectorBtn.onclick = (e) => {
      e.stopPropagation();
      const menu = document.getElementById('model-dropdown-menu');
      menu.classList.toggle('show');
    };
  }

  document.addEventListener('click', () => {
    const menu = document.getElementById('model-dropdown-menu');
    if (menu) menu.classList.remove('show');
  });

  if (themeToggleInput) {
    themeToggleInput.onchange = () => {
      setTheme(themeToggleInput.checked ? 'light' : 'dark');
    };
  }

  if (langToggleBtn) {
    langToggleBtn.onclick = () => {
      const nextLang = state.language === 'ar' ? 'en' : 'ar';
      setLanguage(nextLang);
    };
  }
}

function toggleSidebar() {
  const sidebar = document.getElementById('sidebar');
  const backdrop = document.getElementById('sidebar-backdrop');
  if (window.innerWidth <= 900) {
    sidebar.classList.toggle('open');
    backdrop.classList.toggle('open');
  } else {
    sidebar.classList.toggle('collapsed');
  }
}

function closeSidebar() {
  const sidebar = document.getElementById('sidebar');
  const backdrop = document.getElementById('sidebar-backdrop');
  if (window.innerWidth <= 900) {
    sidebar.classList.remove('open');
    backdrop.classList.remove('open');
  } else {
    sidebar.classList.add('collapsed');
  }
}

function selectModel(mode, name, desc) {
  state.activeMode = mode;
  document.getElementById('selected-model-name').textContent = name;
  document.getElementById('selected-model-desc').textContent = desc;

  document.querySelectorAll('.model-option').forEach(opt => {
    opt.classList.toggle('active', opt.dataset.mode === mode);
  });
}

function setTheme(theme) {
  state.theme = theme;
  localStorage.setItem('unimate_theme', theme);
  const body = document.getElementById('app-body');
  const themeToggleInput = document.getElementById('themeToggle');

  if (theme === 'dark') {
    body.classList.remove('light-mode');
    body.classList.add('dark-mode');
    if (themeToggleInput) themeToggleInput.checked = false;
  } else {
    body.classList.remove('dark-mode');
    body.classList.add('light-mode');
    if (themeToggleInput) themeToggleInput.checked = true;
  }
}

function setLanguage(lang) {
  state.language = lang;
  localStorage.setItem('unimate_lang', lang);
  document.documentElement.lang = lang;
  document.documentElement.dir = lang === 'ar' ? 'rtl' : 'ltr';

  const langText = document.getElementById('lang-text');
  if (langText) langText.textContent = lang === 'ar' ? 'English' : 'العربية';

  // Update UI strings from dictionary
  const dict = i18n[lang];
  document.querySelectorAll('[data-i18n]').forEach(el => {
    const key = el.getAttribute('data-i18n');
    if (dict[key]) el.textContent = dict[key];
  });

  document.querySelectorAll('[data-i18n-placeholder]').forEach(el => {
    const key = el.getAttribute('data-i18n-placeholder');
    if (dict[key]) el.placeholder = dict[key];
  });

  if (typeof renderChatHistoryList === 'function') renderChatHistoryList();
  if (typeof updateAuthUI === 'function') updateAuthUI(state.currentUser);
  if (typeof refreshGpaLanguage === 'function') refreshGpaLanguage();
  if (typeof renderPrereqPlan === 'function') renderPrereqPlan();
}

/* ===================================================================
   MODALS & AUTHENTICATION CONTROLLER (SQL BACKEND)
   =================================================================== */
function openModal(modalId) {
  const modal = document.getElementById(modalId);
  if (modal) modal.classList.add('open');
}

function closeModal(modalId) {
  const modal = document.getElementById(modalId);
  if (modal) modal.classList.remove('open');
}

function openSettingsModal() {
  openModal('settings-modal');
}

function openAuthModal(initialTab = 'login') {
  switchAuthTab(initialTab);
  setAuthAlert('', '');
  openModal('auth-modal');
}

function switchAuthTab(tab) {
  const loginBtn = document.getElementById('tab-login-btn');
  const regBtn = document.getElementById('tab-register-btn');
  const loginForm = document.getElementById('login-form');
  const regForm = document.getElementById('register-form');
  const modalTitle = document.getElementById('auth-modal-title');

  if (tab === 'login') {
    if (loginBtn) loginBtn.classList.add('active');
    if (regBtn) regBtn.classList.remove('active');
    if (loginForm) loginForm.style.display = 'block';
    if (regForm) regForm.style.display = 'none';
    if (modalTitle) modalTitle.textContent = 'تسجيل دخول الطالب الجامعي';
  } else {
    if (loginBtn) loginBtn.classList.remove('active');
    if (regBtn) regBtn.classList.add('active');
    if (loginForm) loginForm.style.display = 'none';
    if (regForm) regForm.style.display = 'block';
    if (modalTitle) modalTitle.textContent = 'إنشاء حساب طالب جديد';
  }
}

function setAuthAlert(msg, type = 'error') {
  const box = document.getElementById('auth-alert');
  if (!box) return;
  if (!msg) {
    box.style.display = 'none';
    box.textContent = '';
    return;
  }
  box.textContent = msg;
  box.className = `auth-alert ${type}`;
  box.style.display = 'block';
}

async function submitLogin(event) {
  event.preventDefault();
  const studentId = document.getElementById('login-student-id').value.trim();
  const password = document.getElementById('login-password').value.trim();
  const btn = document.getElementById('login-submit-btn');

  if (!studentId || !password) {
    setAuthAlert('يرجى إدخال الرقم الجامعي وكلمة المرور', 'error');
    return;
  }

  if (!/^\d{7}$/.test(studentId)) {
    setAuthAlert('الرقم الجامعي يجب أن يتكون من 7 أرقام فقط', 'error');
    return;
  }

  btn.disabled = true;
  btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> جاري التحقق...`;

  try {
    const res = await fetch('/api/auth/login', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ student_id: studentId, password })
    });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.detail || 'فشل تسجيل الدخول');
    }

    state.token = data.token;
    localStorage.setItem('unimate_token', data.token);
    updateAuthUI(data.user);
    closeModal('auth-modal');
    showToast(`مرحباً بك يا ${data.user.full_name}! تم تسجيل الدخول بنجاح.`, 'success');

  } catch (err) {
    setAuthAlert(err.message, 'error');
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<i class="fa-solid fa-arrow-right-to-bracket"></i> دخول إلى الحساب`;
  }
}

async function submitRegister(event) {
  event.preventDefault();
  const studentId = document.getElementById('reg-student-id').value.trim();
  const fullName = document.getElementById('reg-fullname').value.trim().replace(/\s+/g, ' ');
  const major = document.getElementById('reg-major').value;
  const password = document.getElementById('reg-password').value.trim();
  const btn = document.getElementById('register-submit-btn');

  if (!studentId || !fullName || !password) {
    setAuthAlert('يرجى ملء جميع الحقول المطلوبة', 'error');
    return;
  }

  if (!/^\d{7}$/.test(studentId)) {
    setAuthAlert('الرقم الجامعي يجب أن يتكون من 7 أرقام فقط', 'error');
    return;
  }

  if (fullName.length > 30) {
    setAuthAlert('الاسم الثلاثي يجب ألا يتجاوز 30 حرفاً', 'error');
    return;
  }

  if (!/^[\u0621-\u064A\u0671-\u06D3a-zA-Z\s]+$/.test(fullName)) {
    setAuthAlert('الاسم يجب أن يحتوي على حروف فقط بدون أرقام أو رموز', 'error');
    return;
  }

  if (fullName.split(' ').length !== 3) {
    setAuthAlert('يرجى إدخال الاسم الثلاثي (الاسم الأول واسم الأب واسم العائلة)', 'error');
    return;
  }

  btn.disabled = true;
  btn.innerHTML = `<i class="fa-solid fa-spinner fa-spin"></i> جاري إنشاء الحساب...`;

  try {
    const res = await fetch('/api/auth/register', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        student_id: studentId,
        full_name: fullName,
        major,
        password
      })
    });
    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.detail || 'فشل إنشاء الحساب');
    }

    state.token = data.token;
    localStorage.setItem('unimate_token', data.token);
    updateAuthUI(data.user);
    closeModal('auth-modal');
    showToast(`تهانينا يا ${data.user.full_name}! تم إنشاء حسابك وحفظ تخصصك بنجاح.`, 'success');

  } catch (err) {
    setAuthAlert(err.message, 'error');
  } finally {
    btn.disabled = false;
    btn.innerHTML = `<i class="fa-solid fa-user-check"></i> إنشاء الحساب والبدء الآن`;
  }
}

async function handleLogout(event) {
  if (event) event.stopPropagation();

  if (state.token) {
    try {
      await fetch('/api/auth/logout', {
        method: 'POST',
        headers: { 'Authorization': `Bearer ${state.token}` }
      });
    } catch (e) {}
  }

  // Clear authentication token
  localStorage.removeItem('unimate_token');
  state.token = null;
  state.currentUser = null;

  // Clear chat session and stored conversations
  localStorage.removeItem('unimate_chats');
  state.chats = {};
  state.currentChatId = null;

  // Wipe chat stream from DOM and show clean welcome screen
  resetToHome();
  renderChatHistoryList();

  // Reset student profile in sidebar & header
  updateAuthUI(null);

  // Modern Toast notification
  showToast('تم تسجيل الخروج بنجاح وتم مسح المحادثة السابقة.', 'info');
}

function handleUserProfileClick() {
  if (state.currentUser) {
    openSettingsModal();
  } else {
    openAuthModal('login');
  }
}

function updateAuthUI(user) {
  state.currentUser = user;

  const displayNameEl = document.getElementById('user-display-name');
  const userMajorEl = document.getElementById('user-display-major');
  const logoutMiniBtn = document.getElementById('logout-mini-btn');
  const navAuthLabel = document.getElementById('nav-auth-label');
  const navAuthIcon = document.getElementById('nav-auth-icon');
  const settingsName = document.getElementById('settings-student-name');
  const settingsUsername = document.getElementById('settings-student-username');
  const uniToolsSection = document.getElementById('uni-tools-section');

  if (user) {
    // Logged in
    if (uniToolsSection) uniToolsSection.style.display = '';
    setMajor(user.major || state.major);
    if (displayNameEl) displayNameEl.textContent = user.full_name;
    if (userMajorEl) {
      userMajorEl.innerHTML = `<i class="fa-solid fa-graduation-cap"></i> ${escapeHtml(user.major || state.major)}`;
      userMajorEl.style.display = '';
    }
    if (logoutMiniBtn) logoutMiniBtn.style.display = 'block';

    if (navAuthLabel) navAuthLabel.textContent = user.full_name.split(' ')[0];
    if (navAuthIcon) navAuthIcon.className = 'fa-solid fa-user-graduate';
    const navAuthBtn = document.getElementById('nav-auth-btn');
    if (navAuthBtn) navAuthBtn.title = state.language === 'en' ? 'Account Settings' : 'إعدادات الحساب';

    if (settingsName) settingsName.textContent = user.full_name;
    if (settingsUsername) settingsUsername.textContent = user.student_id ? `الرقم الجامعي: ${user.student_id}` : `@${user.username}`;

    if (typeof loadStudyPlanIntoGPA === 'function') loadStudyPlanIntoGPA();
    if (typeof loadPassedCourses === 'function') loadPassedCourses();
  } else {
    // Guest
    if (uniToolsSection) uniToolsSection.style.display = 'none';
    if (displayNameEl) displayNameEl.textContent = i18n[state.language]?.guest_name || 'طالب جامعي';
    if (userMajorEl) {
      userMajorEl.innerHTML = '';
      userMajorEl.style.display = 'none';
    }
    if (logoutMiniBtn) logoutMiniBtn.style.display = 'none';

    if (navAuthLabel) navAuthLabel.textContent = i18n[state.language]?.login_btn || 'تسجيل الدخول';
    if (navAuthIcon) navAuthIcon.className = 'fa-solid fa-user-lock';
    const navAuthBtn = document.getElementById('nav-auth-btn');
    if (navAuthBtn) navAuthBtn.title = state.language === 'en' ? 'Login / Register' : 'تسجيل الدخول / إنشاء حساب';

    if (settingsName) settingsName.textContent = i18n[state.language]?.guest_name || 'طالب جامعي';
    if (settingsUsername) settingsUsername.textContent = '@student';

    if (typeof clearGpaCourses === 'function') clearGpaCourses();
    if (typeof loadPassedCourses === 'function') loadPassedCourses();
  }
}

async function saveSettings() {
  // Student major is locked to their account and cannot be changed
  closeModal('settings-modal');
}

/* ===================================================================
   GPA CALCULATOR
   =================================================================== */
let currentGpaScale = 5.0;

function isBrowserEnglish() {
  const browserLang = (navigator.language || navigator.userLanguage || state.language || 'ar').toLowerCase();
  if (browserLang.startsWith('ar')) return false;
  if (browserLang.startsWith('en')) return true;
  return state.language === 'en';
}

function getCourseDisplayName(course) {
  if (!course) return '';
  return isBrowserEnglish()
    ? (course.name_en || course.name_ar || '')
    : (course.name_ar || course.name_en || '');
}

async function fetchStudyPlan(forceRefresh = false) {
  if (!forceRefresh && Array.isArray(state.studyPlan) && state.studyPlan.length > 0) {
    return state.studyPlan;
  }
  state.studyPlanError = null;
  try {
    const res = await fetch('/api/study-plan');
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    state.studyPlan = Array.isArray(data.courses) ? data.courses : [];
    if (state.studyPlan.length === 0) {
      state.studyPlanError = 'empty';
    }
    return state.studyPlan;
  } catch (err) {
    console.warn('Study plan load error:', err);
    state.studyPlanError = err.message || 'error';
    return [];
  }
}

function requireStudentLogin() {
  if (state.currentUser) return true;
  showToast(
    state.language === 'ar'
      ? '🔒 يرجى تسجيل الدخول أولاً للوصول إلى أدوات الطالب الجامعي'
      : '🔒 Please log in first to access university student tools',
    'info',
    3000
  );
  openAuthModal('login');
  return false;
}

function openGpaModal() {
  if (!requireStudentLogin()) return;
  openModal('gpa-modal');
  if (state.currentUser) {
    const tbody = document.getElementById('courses-tbody');
    if (tbody && tbody.querySelectorAll('tr.course-row').length === 0) {
      loadStudyPlanIntoGPA();
    }
  }
}

function setGpaScale(scale) {
  currentGpaScale = scale;
  document.getElementById('scale-5-btn').classList.toggle('active', scale === 5.0);
  document.getElementById('scale-4-btn').classList.toggle('active', scale === 4.0);

  // Update grade dropdowns
  document.querySelectorAll('.course-grade-select').forEach(select => {
    const currentVal = select.value;
    select.innerHTML = getGradeOptionsHTML(scale);
    select.value = currentVal;
  });
}

function getGradeOptionsHTML(scale) {
  if (scale === 5.0) {
    return `
      <option value="">--</option>
      <option value="A+">A+ (5.00)</option>
      <option value="A">A (4.75)</option>
      <option value="B+">B+ (4.50)</option>
      <option value="B">B (4.00)</option>
      <option value="C+">C+ (3.50)</option>
      <option value="C">C (3.00)</option>
      <option value="D+">D+ (2.50)</option>
      <option value="D">D (2.00)</option>
      <option value="F">F (1.00)</option>
    `;
  } else {
    return `
      <option value="">--</option>
      <option value="A+">A+ (4.00)</option>
      <option value="A">A (4.00)</option>
      <option value="A-">A- (3.70)</option>
      <option value="B+">B+ (3.30)</option>
      <option value="B">B (3.00)</option>
      <option value="B-">B- (2.70)</option>
      <option value="C+">C+ (2.30)</option>
      <option value="C">C (2.00)</option>
      <option value="C-">C- (1.70)</option>
      <option value="D+">D+ (1.30)</option>
      <option value="D">D (1.00)</option>
      <option value="F">F (0.00)</option>
    `;
  }
}

function clearGpaCourses() {
  const tbody = document.getElementById('courses-tbody');
  if (!tbody) return;
  const hint = i18n[state.language]?.gpa_empty_hint || 'سجّل دخولك لتحميل مواد خطتك الدراسية تلقائياً، أو أضف مقرراً يدوياً.';
  tbody.innerHTML = `
    <tr class="gpa-empty-row">
      <td colspan="4" class="gpa-empty-cell">${escapeHtml(hint)}</td>
    </tr>
  `;
  const banner = document.getElementById('gpa-result-banner');
  if (banner) banner.style.display = 'none';
}

function getLevelLabel(level) {
  return state.language === 'en' ? `Level ${level}` : `المستوى ${level}`;
}

async function loadStudyPlanIntoGPA() {
  const tbody = document.getElementById('courses-tbody');
  if (!tbody) return;
  const courses = await fetchStudyPlan();
  if (!state.currentUser) {
    clearGpaCourses();
    return;
  }
  if (!courses.length) {
    clearGpaCourses();
    return;
  }

  tbody.innerHTML = '';
  const levelsMap = new Map();
  courses.forEach(c => {
    const lvl = c.level || 1;
    if (!levelsMap.has(lvl)) levelsMap.set(lvl, []);
    levelsMap.get(lvl).push(c);
  });

  const sortedLevels = Array.from(levelsMap.keys()).sort((a, b) => a - b);
  sortedLevels.forEach(lvl => {
    const divider = document.createElement('tr');
    divider.className = 'gpa-level-divider';
    divider.setAttribute('data-level', String(lvl));
    divider.innerHTML = `
      <td colspan="4">
        <div class="gpa-level-badge">
          <i class="fa-solid fa-layer-group"></i>
          <span>${escapeHtml(getLevelLabel(lvl))}</span>
        </div>
      </td>
    `;
    tbody.appendChild(divider);

    levelsMap.get(lvl).forEach(course => {
      const displayName = getCourseDisplayName(course);
      addCourseRow(displayName, course.credit, '', course.course_id);
    });
  });
}

function refreshGpaLanguage() {
  const tbody = document.getElementById('courses-tbody');
  if (!tbody) return;

  const emptyCell = tbody.querySelector('.gpa-empty-cell');
  if (emptyCell) {
    emptyCell.textContent = i18n[state.language]?.gpa_empty_hint || '';
  }

  tbody.querySelectorAll('tr.gpa-level-divider').forEach(row => {
    const lvl = row.getAttribute('data-level');
    const span = row.querySelector('.gpa-level-badge span');
    if (span && lvl) span.textContent = getLevelLabel(lvl);
  });

  if (Array.isArray(state.studyPlan) && state.studyPlan.length > 0) {
    const planById = new Map(state.studyPlan.map(c => [c.course_id, c]));
    tbody.querySelectorAll('tr.course-row[data-course-id]').forEach(row => {
      const cid = row.getAttribute('data-course-id');
      const course = planById.get(cid);
      const input = row.querySelector('.course-name-input');
      if (course && input) {
        input.value = getCourseDisplayName(course);
      }
    });
  }
}

function addCourseRow(name = '', credits = 3, grade = '', courseId = '') {
  const tbody = document.getElementById('courses-tbody');
  if (!tbody) return;
  const emptyRow = tbody.querySelector('.gpa-empty-row');
  if (emptyRow) emptyRow.remove();

  const placeholder = state.language === 'en' ? 'Course name' : 'اسم المادة';
  const deleteTitle = state.language === 'en' ? 'Delete' : 'حذف';
  const tr = document.createElement('tr');
  tr.className = 'course-row';
  if (courseId) tr.setAttribute('data-course-id', courseId);
  tr.innerHTML = `
    <td><input type="text" class="course-name-input" value="${escapeHtml(name)}" placeholder="${placeholder}"></td>
    <td><input type="number" class="course-credits-input" value="${credits}" min="1" max="12"></td>
    <td>
      <select class="course-grade-select">
        ${getGradeOptionsHTML(currentGpaScale)}
      </select>
    </td>
    <td>
      <button class="icon-btn" onclick="this.closest('tr').remove()" style="color: #ef4444;" title="${deleteTitle}">
        <i class="fa-solid fa-trash-can"></i>
      </button>
    </td>
  `;
  tbody.appendChild(tr);
  if (grade) {
    tr.querySelector('.course-grade-select').value = grade;
  }
}

async function calculateGPA() {
  const prevGpa = parseFloat(document.getElementById('prev-gpa').value) || 0;
  const prevCredits = parseFloat(document.getElementById('prev-credits').value) || 0;

  const rows = document.querySelectorAll('#courses-tbody tr.course-row');
  const courses = [];

  rows.forEach(r => {
    const name = r.querySelector('.course-name-input').value.trim() || (state.language === 'en' ? 'Course' : 'مقرر');
    const credits = parseFloat(r.querySelector('.course-credits-input').value) || 0;
    const grade = r.querySelector('.course-grade-select').value;
    if (credits > 0 && grade) {
      courses.push({ name, credits, grade });
    }
  });

  if (courses.length === 0) {
    showToast(state.language === 'en' ? 'Please select a grade for at least one course with valid credits.' : 'يرجى اختيار الدرجة لمقرر واحد على الأقل بساعات صحيحة.', 'error');
    return;
  }

  try {
    const res = await fetch('/api/gpa/calculate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        scale: currentGpaScale,
        previous_gpa: prevGpa,
        previous_credits: prevCredits,
        courses: courses
      })
    });

    const data = await res.json();
    const banner = document.getElementById('gpa-result-banner');
    document.getElementById('res-sem-gpa').textContent = `${data.semester_gpa} / ${data.scale}`;
    document.getElementById('res-cum-gpa').textContent = `${data.cumulative_gpa} / ${data.scale}`;
    
    const standingEl = document.getElementById('res-standing');
    standingEl.textContent = data.standing;
    standingEl.style.color = data.standing_color;

    banner.style.display = 'grid';
  } catch (err) {
    showToast(`خطأ أثناء الحساب: ${err.message}`, 'error');
  }
}

/* ===================================================================
   POMODORO TIMER
   =================================================================== */
function openPomodoroModal() {
  if (!requireStudentLogin()) return;
  openModal('pomodoro-modal');
}

function setPomodoroMode(mode) {
  pomoMode = mode;
  clearInterval(pomoTimer);
  pomoRunning = false;

  document.getElementById('pomo-work-tab').classList.toggle('active', mode === 'work');
  document.getElementById('pomo-short-tab').classList.toggle('active', mode === 'short');
  document.getElementById('pomo-long-tab').classList.toggle('active', mode === 'long');

  if (mode === 'work') pomoSeconds = 25 * 60;
  else if (mode === 'short') pomoSeconds = 5 * 60;
  else if (mode === 'long') pomoSeconds = 15 * 60;

  updatePomodoroDisplay();
  document.getElementById('timer-btn-text').textContent = 'ابدأ الجلسة';
}

function togglePomodoro() {
  if (pomoRunning) {
    clearInterval(pomoTimer);
    pomoRunning = false;
    document.getElementById('timer-btn-text').textContent = 'استئناف';
    document.getElementById('timer-status-text').textContent = 'مؤقت متوقف مؤقتاً';
  } else {
    pomoRunning = true;
    document.getElementById('timer-btn-text').textContent = 'إيقاف مؤقت';
    document.getElementById('timer-status-text').textContent = pomoMode === 'work' ? '🔥 في جلسة تركيز عميق' : '☕ في فترة استراحة';
    
    pomoTimer = setInterval(() => {
      pomoSeconds--;
      updatePomodoroDisplay();

      if (pomoSeconds <= 0) {
        clearInterval(pomoTimer);
        pomoRunning = false;
        playTimerSound();
        const msg = pomoMode === 'work' ? '🎉 انتهت جلسة المذاكرة! حان وقت استراحة قصيرة.' : '🔔 انتهت الاستراحة! استعد للمذاكرة.';
        showToast(msg, 'success', 5000);
        setPomodoroMode(pomoMode === 'work' ? 'short' : 'work');
      }
    }, 1000);
  }
}

function resetPomodoro() {
  setPomodoroMode(pomoMode);
}

function updatePomodoroDisplay() {
  const m = Math.floor(pomoSeconds / 60).toString().padStart(2, '0');
  const s = (pomoSeconds % 60).toString().padStart(2, '0');
  const display = document.getElementById('timer-display');
  if (display) display.textContent = `${m}:${s}`;
}

function playTimerSound() {
  const audio = document.getElementById('timer-sound');
  if (audio) {
    audio.play().catch(() => {});
  }
}

/* ===================================================================
   FLASHCARDS (3D FLIP)
   =================================================================== */
function openFlashcardsModal() {
  openModal('flashcards-modal');
}

async function requestFlashcards(topic = '') {
  const input = document.getElementById('flashcard-topic-input');
  const queryTopic = topic || (input ? input.value.trim() : '') || 'مفاهيم جامعية';

  try {
    const res = await fetch('/api/flashcards/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ topic: queryTopic })
    });
    const data = await res.json();
    currentDeck = data.flashcards;
    currentCardIndex = 0;
    renderCurrentFlashcard();
  } catch (err) {
    showToast('تعذر تحميل البطاقات', 'error');
  }
}

function renderCurrentFlashcard() {
  if (!currentDeck || currentDeck.length === 0) return;
  const card = currentDeck[currentCardIndex];

  document.getElementById('fc-question').textContent = card.question;
  document.getElementById('fc-answer').textContent = card.answer;
  document.getElementById('fc-category').textContent = card.category;
  document.getElementById('fc-counter').textContent = `${currentCardIndex + 1} / ${currentDeck.length}`;

  const inner = document.getElementById('flashcard-inner');
  if (inner) inner.classList.remove('flipped');
}

function flipFlashcard() {
  const inner = document.getElementById('flashcard-inner');
  if (inner) inner.classList.toggle('flipped');
}

function nextFlashcard() {
  if (currentDeck.length === 0) return;
  currentCardIndex = (currentCardIndex + 1) % currentDeck.length;
  renderCurrentFlashcard();
}

function prevFlashcard() {
  if (currentDeck.length === 0) return;
  currentCardIndex = (currentCardIndex - 1 + currentDeck.length) % currentDeck.length;
  renderCurrentFlashcard();
}

/* ===================================================================
   PRACTICE QUIZ
   =================================================================== */
function openQuizModal() {
  openModal('quiz-modal');
  if (currentQuiz.length === 0) {
    requestQuiz();
  }
}

async function requestQuiz() {
  const input = document.getElementById('quiz-topic-input');
  const topic = (input ? input.value.trim() : '') || state.major;

  const listEl = document.getElementById('quiz-questions-list');
  listEl.innerHTML = `<div style="text-align: center; padding: 20px;"><i class="fa-solid fa-spinner fa-spin"></i> جاري إعداد أسئلة الاختبار الأكاديمي...</div>`;
  document.getElementById('quiz-score-banner').style.display = 'none';
  quizAnswers = {};

  try {
    const res = await fetch('/api/quiz/generate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ topic })
    });
    const data = await res.json();
    currentQuiz = data.questions;
    renderQuizQuestions();
  } catch (err) {
    listEl.innerHTML = `<div style="color: #ef4444;">تعذر إنشاء الاختبار، يرجى المحاولة لاحقاً.</div>`;
  }
}

function renderQuizQuestions() {
  const listEl = document.getElementById('quiz-questions-list');
  listEl.innerHTML = '';

  currentQuiz.forEach((q, idx) => {
    const card = document.createElement('div');
    card.className = 'quiz-card';

    let optionsHtml = '';
    q.options.forEach((opt, optIdx) => {
      optionsHtml += `
        <button class="quiz-option-btn" onclick="selectQuizOption(${idx}, ${optIdx}, this)">
          ${escapeHtml(opt)}
        </button>
      `;
    });

    card.innerHTML = `
      <div class="quiz-question-title">${idx + 1}. ${escapeHtml(q.question)}</div>
      <div class="quiz-options">${optionsHtml}</div>
      <div class="quiz-explanation" id="quiz-expl-${idx}" style="display: none;">
        💡 <strong>الشرح:</strong> ${escapeHtml(q.explanation)}
      </div>
    `;
    listEl.appendChild(card);
  });
}

function selectQuizOption(qIdx, optIdx, btn) {
  const q = currentQuiz[qIdx];
  const card = btn.closest('.quiz-card');
  const allBtns = card.querySelectorAll('.quiz-option-btn');

  // Disable all options for this question
  allBtns.forEach(b => b.disabled = true);

  quizAnswers[qIdx] = optIdx;

  if (optIdx === q.correct) {
    btn.classList.add('correct');
  } else {
    btn.classList.add('wrong');
    allBtns[q.correct].classList.add('correct');
  }

  // Show explanation
  const explEl = document.getElementById(`quiz-expl-${qIdx}`);
  if (explEl) explEl.style.display = 'block';

  // Check if all answered
  if (Object.keys(quizAnswers).length === currentQuiz.length) {
    let score = 0;
    currentQuiz.forEach((item, i) => {
      if (quizAnswers[i] === item.correct) score++;
    });
    const banner = document.getElementById('quiz-score-banner');
    document.getElementById('quiz-score-display').textContent = `${score} / ${currentQuiz.length}`;
    banner.style.display = 'block';
  }
}

/* ===================================================================
   UTILITIES
   =================================================================== */
function showToast(message, type = 'info', duration = 3500) {
  let container = document.getElementById('toast-container');
  if (!container) {
    container = document.createElement('div');
    container.id = 'toast-container';
    container.className = 'toast-container';
    document.body.appendChild(container);
  }

  const toast = document.createElement('div');
  toast.className = `toast-item ${type}`;

  const iconMap = {
    success: '<i class="fa-solid fa-circle-check toast-icon"></i>',
    error: '<i class="fa-solid fa-circle-exclamation toast-icon"></i>',
    info: '<i class="fa-solid fa-circle-info toast-icon"></i>'
  };

  toast.innerHTML = `${iconMap[type] || iconMap.info}<span>${escapeHtml(message)}</span>`;
  container.appendChild(toast);

  requestAnimationFrame(() => toast.classList.add('show'));

  setTimeout(() => {
    toast.classList.remove('show');
    toast.classList.add('hide');
    setTimeout(() => toast.remove(), 400);
  }, duration);
}

function escapeHtml(text) {
  if (!text) return '';
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#039;');
}


/* ===================================================================
   PREREQUISITE ANALYZER & STUDY PLAN TRACKER
   =================================================================== */
async function openPrereqModal() {
  if (!requireStudentLogin()) return;
  openModal('prereq-modal');
  await fetchStudyPlan();
  await loadPassedCourses();
  renderPrereqPlan();
}

function switchPrereqTab(tab) {
  const planTab = document.getElementById('prereq-plan-tab');
  const bertTab = document.getElementById('prereq-bert-tab');
  const planBtn = document.getElementById('prereq-tab-plan-btn');
  const bertBtn = document.getElementById('prereq-tab-bert-btn');

  if (tab === 'bert') {
    if (planTab) planTab.style.display = 'none';
    if (bertTab) bertTab.style.display = 'block';
    if (planBtn) planBtn.classList.remove('active');
    if (bertBtn) bertBtn.classList.add('active');
    const input = document.getElementById('prereq-input');
    if (input) setTimeout(() => input.focus(), 100);
  } else {
    if (planTab) planTab.style.display = 'block';
    if (bertTab) bertTab.style.display = 'none';
    if (planBtn) planBtn.classList.add('active');
    if (bertBtn) bertBtn.classList.remove('active');
  }
}

async function loadPassedCourses() {
  if (state.token && state.currentUser) {
    try {
      const res = await fetch('/api/prereq/passed', {
        headers: { 'Authorization': `Bearer ${state.token}` }
      });
      if (res.ok) {
        const data = await res.json();
        state.passedCourses = Array.isArray(data.passed_courses) ? data.passed_courses : [];
        renderPrereqPlan();
        return;
      }
    } catch (err) {
      console.warn('Could not load passed courses:', err);
    }
  }
  try {
    const saved = JSON.parse(localStorage.getItem('unimate_guest_passed_courses') || '[]');
    state.passedCourses = Array.isArray(saved) ? saved : [];
  } catch {
    state.passedCourses = [];
  }
  renderPrereqPlan();
}

async function toggleCoursePassed(courseId) {
  const isCurrentlyPassed = state.passedCourses.includes(courseId);
  const nextPassed = !isCurrentlyPassed;

  if (nextPassed) {
    if (!state.passedCourses.includes(courseId)) state.passedCourses.push(courseId);
  } else {
    state.passedCourses = state.passedCourses.filter(id => id !== courseId);
  }
  renderPrereqPlan();

  if (state.token && state.currentUser) {
    try {
      const res = await fetch('/api/prereq/passed', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Authorization': `Bearer ${state.token}`
        },
        body: JSON.stringify({ course_id: courseId, passed: nextPassed })
      });
      if (res.ok) {
        const data = await res.json();
        state.passedCourses = Array.isArray(data.passed_courses) ? data.passed_courses : state.passedCourses;
        renderPrereqPlan();
      }
    } catch (err) {
      console.warn('Failed to sync passed course:', err);
    }
  } else {
    localStorage.setItem('unimate_guest_passed_courses', JSON.stringify(state.passedCourses));
  }
}

function renderPrereqPlan() {
  const container = document.getElementById('prereq-levels-container');
  if (!container) return;

  const courses = state.studyPlan || [];
  const passedSet = new Set(state.passedCourses || []);
  const isEn = state.language === 'en';

  let passedCount = 0;
  let availableCount = 0;

  const levelsMap = new Map();
  courses.forEach(c => {
    const isPassed = passedSet.has(c.course_id);
    const missing = (c.prerequisites || []).filter(p => !passedSet.has(p));
    if (isPassed) passedCount++;
    else if (missing.length === 0) availableCount++;

    const lvl = c.level || 1;
    if (!levelsMap.has(lvl)) levelsMap.set(lvl, []);
    levelsMap.get(lvl).push({ ...c, isPassed, missing });
  });

  const totalEl = document.getElementById('prereq-total-count');
  const passedEl = document.getElementById('prereq-passed-count');
  const availEl = document.getElementById('prereq-available-count');
  if (totalEl) totalEl.textContent = String(courses.length);
  if (passedEl) passedEl.textContent = String(passedCount);
  if (availEl) availEl.textContent = String(availableCount);

  if (courses.length === 0) {
    let msg = isEn ? 'Loading study plan...' : 'جاري تحميل الخطة الدراسية...';
    if (state.studyPlanError) {
      msg = isEn
        ? 'Could not load the study plan from the server. Make sure Study_Plan.csv and /api/study-plan are deployed.'
        : 'تعذر تحميل الخطة الدراسية من السيرفر. تأكد من رفع ملفات الخطة وتحديث السيرفر.';
    }
    container.innerHTML = `
      <div class="prereq-empty-msg">
        <p>${escapeHtml(msg)}</p>
        ${state.studyPlanError ? `<button type="button" class="prereq-tab-btn active" onclick="openPrereqModal()">${isEn ? 'Retry' : 'إعادة المحاولة'}</button>` : ''}
      </div>
    `;
    return;
  }

  const sortedLevels = Array.from(levelsMap.keys()).sort((a, b) => a - b);
  container.innerHTML = sortedLevels.map(lvl => {
    const levelTitle = isEn ? `Level ${lvl}` : `المستوى ${lvl}`;
    const levelCourses = levelsMap.get(lvl);

    const cardsHtml = levelCourses.map(c => {
      const name = getCourseDisplayName(c);
      const creditsText = isEn ? `${c.credit} cr` : `${c.credit} ساعات`;
      const passBtnLabel = isEn ? 'Pass' : 'اجتياز';

      let prereqHtml = '';
      if (!c.prerequisites || c.prerequisites.length === 0) {
        prereqHtml = `<span class="prereq-none">${isEn ? 'No prerequisites' : 'بدون متطلبات سابقة'}</span>`;
      } else {
        const chips = c.prerequisites.map(pid => {
          const ok = passedSet.has(pid);
          return `<span class="prereq-req-chip ${ok ? 'met' : 'unmet'}">${ok ? '<i class="fa-solid fa-check"></i> ' : ''}${escapeHtml(pid)}</span>`;
        }).join('');
        prereqHtml = `<span class="prereq-req-label">${isEn ? 'Prerequisites:' : 'المتطلبات:'}</span> ${chips}`;
      }

      let statusClass = 'locked';
      let statusText = isEn ? 'Locked' : 'مغلقة';
      if (c.isPassed) {
        statusClass = 'passed';
        statusText = isEn ? 'Passed' : 'مجتازة';
      } else if (c.missing.length === 0) {
        statusClass = 'available';
        statusText = isEn ? 'Available' : 'متاحة';
      }

      return `
        <div class="prereq-course-card ${statusClass}">
          <div class="prereq-course-main">
            <div class="prereq-course-top">
              <span class="prereq-course-code">${escapeHtml(c.course_id)}</span>
              <span class="prereq-course-name">${escapeHtml(name)}</span>
              <span class="prereq-course-credits">${escapeHtml(creditsText)}</span>
            </div>
            <div class="prereq-course-meta">
              <div class="prereq-course-reqs">${prereqHtml}</div>
              <span class="prereq-status-pill ${statusClass}">${escapeHtml(statusText)}</span>
            </div>
          </div>
          <button
            type="button"
            class="prereq-pass-btn ${c.isPassed ? 'passed' : ''}"
            onclick="toggleCoursePassed('${escapeHtml(c.course_id)}')"
          >
            ${c.isPassed ? '<i class="fa-solid fa-check"></i>' : '<i class="fa-regular fa-circle"></i>'}
            <span>${escapeHtml(passBtnLabel)}</span>
          </button>
        </div>
      `;
    }).join('');

    const countLabel = isEn ? `${levelCourses.length} courses` : `${levelCourses.length} مواد`;
    return `
      <div class="prereq-level-group">
        <button type="button" class="prereq-level-header" onclick="this.parentElement.classList.toggle('collapsed')">
          <span class="prereq-level-title">
            <i class="fa-solid fa-layer-group"></i>
            <span>${escapeHtml(levelTitle)}</span>
          </span>
          <span class="prereq-level-right">
            <span class="prereq-level-count">${escapeHtml(countLabel)}</span>
            <i class="fa-solid fa-chevron-down prereq-level-chevron"></i>
          </span>
        </button>
        <div class="prereq-level-courses">
          ${cardsHtml}
        </div>
      </div>
    `;
  }).join('');
}

function fillPrereqExample(text) {
  const input = document.getElementById('prereq-input');
  if (input) {
    input.value = text;
    predictPrerequisite();
  }
}

async function predictPrerequisite() {
  const input = document.getElementById('prereq-input');
  const btn = document.getElementById('prereq-submit-btn');
  const card = document.getElementById('prereq-result-card');
  const text = input ? input.value.trim() : '';

  if (!text) {
    showToast('يرجى إدخال نص المتطلب أو رمز المادة', 'error');
    return;
  }

  if (btn) {
    btn.disabled = true;
    btn.textContent = 'جاري التحليل...';
  }

  try {
    const res = await fetch('/api/prereq/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text })
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || 'تعذر تحليل المتطلب');
    }

    document.getElementById('prereq-label-badge').textContent = data.label;
    document.getElementById('prereq-confidence').textContent = `${data.confidence}%`;
    document.getElementById('prereq-label-desc').textContent = data.label_ar || data.label;

    const probsList = document.getElementById('prereq-probs-list');
    probsList.innerHTML = Object.entries(data.probabilities || {})
      .map(([lbl, pct]) => `
        <div class="prereq-prob-row">
          <span class="prereq-prob-label">${escapeHtml(lbl)}</span>
          <div class="prereq-prob-track">
            <div class="prereq-prob-fill" style="width: ${Math.min(100, Math.max(0, pct))}%"></div>
          </div>
          <span class="prereq-prob-val">${pct}%</span>
        </div>
      `)
      .join('');

    if (card) card.style.display = 'block';
  } catch (err) {
    showToast(err.message || 'حدث خطأ أثناء الاتصال بالموديل المحلي', 'error');
  } finally {
    if (btn) {
      btn.disabled = false;
      btn.textContent = 'تحليل';
    }
  }
}
