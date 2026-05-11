"""
============================================================
  WEEK 1 — LLM PROMPT ENGINEERING EXPLORER
  Streamlit Web App | AI/ML Internship Project
============================================================

SETUP & RUN:
  pip install streamlit google-generativeai tiktoken
  streamlit run app.py

FEATURES:
  • Zero-Shot Prompting
  • Few-Shot Prompting
  • Chain-of-Thought Prompting
  • Multi-turn Chatbot with Memory
  • Token Counter
"""

import streamlit as st
import google.generativeai as genai
import tiktoken
import time

# ─────────────────────────────────────────────────────────
# PAGE CONFIG — must be the very first Streamlit call
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LLM Prompt Lab",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────
# CUSTOM CSS — clean professional dark-accent theme
# ─────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Main background */
.stApp { background: #0f1117; }

/* Sidebar */
[data-testid="stSidebar"] {
    background: #161b27 !important;
    border-right: 1px solid #2a2f3e;
}
[data-testid="stSidebar"] .stMarkdown p,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] .stRadio label {
    color: #a0a8c0 !important;
    font-size: 13px !important;
}

/* Cards */
.lab-card {
    background: #161b27;
    border: 1px solid #2a2f3e;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 16px;
}
.lab-card-accent {
    background: #161b27;
    border: 1px solid #3b4fd8;
    border-left: 3px solid #5b6ef8;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 16px;
}

/* Page title */
.page-title {
    font-size: 28px;
    font-weight: 600;
    color: #e8eaf6;
    margin-bottom: 4px;
    letter-spacing: -0.5px;
}
.page-sub {
    font-size: 14px;
    color: #6b7394;
    margin-bottom: 28px;
}

/* Section headers */
.sec-header {
    font-size: 13px;
    font-weight: 600;
    color: #5b6ef8;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 8px;
}

/* Output box */
.output-box {
    background: #0d1117;
    border: 1px solid #2a2f3e;
    border-radius: 8px;
    padding: 16px;
    font-family: 'DM Mono', monospace;
    font-size: 13px;
    color: #c9d1e8;
    white-space: pre-wrap;
    line-height: 1.6;
    margin-top: 12px;
}

/* Chat messages */
.chat-user {
    background: #1e2538;
    border: 1px solid #2a2f3e;
    border-radius: 12px 12px 4px 12px;
    padding: 12px 16px;
    margin: 8px 0 8px 40px;
    color: #e8eaf6;
    font-size: 14px;
    line-height: 1.5;
}
.chat-assistant {
    background: #131827;
    border: 1px solid #3b4fd8;
    border-radius: 12px 12px 12px 4px;
    padding: 12px 16px;
    margin: 8px 40px 8px 0;
    color: #c9d1e8;
    font-size: 14px;
    line-height: 1.6;
}
.chat-role {
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 6px;
}
.chat-role-user { color: #7b8cde; }
.chat-role-bot  { color: #5b6ef8; }

/* Token badge */
.token-badge {
    display: inline-block;
    background: #1e2538;
    border: 1px solid #2a2f3e;
    border-radius: 20px;
    padding: 3px 10px;
    font-size: 12px;
    color: #7b8cde;
    font-family: 'DM Mono', monospace;
    margin-top: 8px;
}

/* Technique badge */
.tech-badge {
    display: inline-block;
    background: #1a1f35;
    border: 1px solid #3b4fd8;
    border-radius: 6px;
    padding: 4px 10px;
    font-size: 11px;
    font-weight: 600;
    color: #7b8cde;
    text-transform: uppercase;
    letter-spacing: 0.8px;
    margin-bottom: 12px;
}

/* Streamlit input overrides */
.stTextArea textarea {
    background: #0d1117 !important;
    border: 1px solid #2a2f3e !important;
    color: #c9d1e8 !important;
    font-family: 'DM Mono', monospace !important;
    font-size: 13px !important;
    border-radius: 8px !important;
}
.stTextInput input {
    background: #0d1117 !important;
    border: 1px solid #2a2f3e !important;
    color: #c9d1e8 !important;
    border-radius: 8px !important;
}
.stButton button {
    background: #3b4fd8 !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    padding: 8px 20px !important;
    transition: background 0.2s !important;
}
.stButton button:hover {
    background: #5b6ef8 !important;
}
.stSelectbox select, [data-baseweb="select"] {
    background: #0d1117 !important;
    border-color: #2a2f3e !important;
    color: #c9d1e8 !important;
}

/* Divider */
hr { border-color: #2a2f3e !important; margin: 20px 0 !important; }

/* Success / info */
.stSuccess { background: #0d1f17 !important; border-color: #1d6b3e !important; }
.stInfo    { background: #0d1525 !important; border-color: #1d3b6e !important; }
.stWarning { background: #1f1800 !important; border-color: #6e4e00 !important; }
.stError   { background: #1f0d0d !important; border-color: #6e1d1d !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# SESSION STATE — persists across reruns
# ─────────────────────────────────────────────────────────
if "gemini_model"        not in st.session_state: st.session_state.gemini_model = None
if "api_ready"           not in st.session_state: st.session_state.api_ready = False
if "chat_history"        not in st.session_state: st.session_state.chat_history = []
if "zeroshot_result"     not in st.session_state: st.session_state.zeroshot_result = ""
if "fewshot_result"      not in st.session_state: st.session_state.fewshot_result = ""
if "cot_result_plain"    not in st.session_state: st.session_state.cot_result_plain = ""
if "cot_result_cot"      not in st.session_state: st.session_state.cot_result_cot = ""


# ─────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────

def init_gemini(api_key: str) -> bool:
    """Configure Gemini with the provided API key."""
    try:
        genai.configure(api_key=api_key)
        st.session_state.gemini_model = genai.GenerativeModel("gemini-1.5-flash")
        # Quick test call to validate the key
        st.session_state.gemini_model.generate_content("hi")
        st.session_state.api_ready = True
        return True
    except Exception as e:
        st.session_state.api_ready = False
        return False


def call_gemini(messages: list[dict]) -> str:
    """
    Send a list of {role, content} messages to Gemini.
    Converts OpenAI-style format to Gemini format internally.
    """
    if not st.session_state.api_ready:
        return "⚠️ Please enter your API key in the sidebar first."
    try:
        gemini_msgs = []
        system_text = ""
        for msg in messages:
            if msg["role"] == "system":
                system_text = msg["content"] + "\n\n"
            elif msg["role"] == "user":
                text = (system_text + msg["content"]) if system_text else msg["content"]
                gemini_msgs.append({"role": "user", "parts": [text]})
                system_text = ""
            elif msg["role"] == "assistant":
                gemini_msgs.append({"role": "model", "parts": [msg["content"]]})
        response = st.session_state.gemini_model.generate_content(gemini_msgs)
        return response.text.strip()
    except Exception as e:
        return f"⚠️ API Error: {str(e)}"


def count_tokens(text: str) -> int:
    """Count tokens using tiktoken (cl100k_base encoding)."""
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def count_history_tokens(history: list[dict]) -> int:
    """Count total tokens across an entire conversation history."""
    enc = tiktoken.get_encoding("cl100k_base")
    total = sum(len(enc.encode(m["content"])) + 4 for m in history) + 2
    return total


# ─────────────────────────────────────────────────────────
# SIDEBAR — API Key + Navigation
# ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🧠 LLM Prompt Lab")
    st.markdown("---")

    # API Key input
    st.markdown("**Gemini API Key**")
    api_key_input = st.text_input(
        label="API Key",
        type="password",
        placeholder="AIzaSy...",
        label_visibility="collapsed",
    )

    if api_key_input:
        if not st.session_state.api_ready:
            with st.spinner("Connecting..."):
                success = init_gemini(api_key_input)
            if success:
                st.success("✅ Connected!")
            else:
                st.error("❌ Invalid key. Try again.")
        else:
            st.success("✅ Connected!")

    st.markdown(
        "<small>Get a free key at<br>"
        "<a href='https://aistudio.google.com/apikey' target='_blank' "
        "style='color:#5b6ef8'>aistudio.google.com/apikey</a></small>",
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # Page navigation
    st.markdown("**Navigation**")
    page = st.radio(
        label="Page",
        options=[
            "🏠 Overview",
            "⚡ Zero-Shot",
            "🎯 Few-Shot",
            "🧩 Chain-of-Thought",
            "💬 Chatbot",
            "🔢 Token Counter",
        ],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(
        "<small style='color:#3d4460'>Week 1 · AI/ML Internship<br>"
        "Powered by Gemini 1.5 Flash</small>",
        unsafe_allow_html=True,
    )


# ─────────────────────────────────────────────────────────
# PAGE: OVERVIEW
# ─────────────────────────────────────────────────────────
if page == "🏠 Overview":
    st.markdown('<div class="page-title">LLM Prompt Engineering Lab</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Week 1 · AI/ML Internship · Interactive demo of core prompting techniques</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("""
        <div class="lab-card-accent">
            <div class="sec-header">What you'll explore</div>
            <p style="color:#a0a8c0; font-size:14px; line-height:1.7; margin:0">
            This app demonstrates 4 core LLM prompting strategies used in production AI systems.
            Each section lets you try the technique live with your own inputs using the Gemini API.
            </p>
        </div>
        """, unsafe_allow_html=True)

        for icon, name, desc in [
            ("⚡", "Zero-Shot", "Ask the model with no examples — relies purely on pre-trained knowledge"),
            ("🎯", "Few-Shot", "Provide 2–3 examples to guide the model's format and style"),
            ("🧩", "Chain-of-Thought", "Add 'think step by step' to improve accuracy on reasoning tasks"),
            ("💬", "Chatbot", "Multi-turn conversation with persistent memory across turns"),
        ]:
            st.markdown(f"""
            <div class="lab-card">
                <div style="font-size:20px;margin-bottom:6px">{icon}</div>
                <div style="font-weight:600;color:#e8eaf6;font-size:15px;margin-bottom:4px">{name}</div>
                <div style="color:#6b7394;font-size:13px">{desc}</div>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="lab-card">
            <div class="sec-header">How to use</div>
            <ol style="color:#a0a8c0; font-size:13px; line-height:2; padding-left:16px; margin:0">
                <li>Paste your Gemini API key in the sidebar</li>
                <li>Pick a technique from the navigation</li>
                <li>Edit the prompt or use the default</li>
                <li>Hit Run and see the live response</li>
                <li>Try the Chatbot for multi-turn memory</li>
            </ol>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="lab-card">
            <div class="sec-header">Key concepts</div>
            <table style="width:100%;font-size:13px;border-collapse:collapse">
                <tr><td style="color:#5b6ef8;padding:5px 0;font-weight:500">Token</td>
                    <td style="color:#a0a8c0;padding:5px 0">~4 characters. LLMs read tokens, not words</td></tr>
                <tr><td style="color:#5b6ef8;padding:5px 0;font-weight:500">Context</td>
                    <td style="color:#a0a8c0;padding:5px 0">The full conversation sent to the model each turn</td></tr>
                <tr><td style="color:#5b6ef8;padding:5px 0;font-weight:500">Temperature</td>
                    <td style="color:#a0a8c0;padding:5px 0">Controls randomness. 0 = deterministic</td></tr>
                <tr><td style="color:#5b6ef8;padding:5px 0;font-weight:500">System prompt</td>
                    <td style="color:#a0a8c0;padding:5px 0">Sets persona and rules before the conversation</td></tr>
            </table>
        </div>
        """, unsafe_allow_html=True)

        if not st.session_state.api_ready:
            st.warning("⚠️ Add your Gemini API key in the sidebar to start.")
        else:
            st.success("✅ API connected! Pick any section to begin.")


# ─────────────────────────────────────────────────────────
# PAGE: ZERO-SHOT
# ─────────────────────────────────────────────────────────
elif page == "⚡ Zero-Shot":
    st.markdown('<div class="page-title">Zero-Shot Prompting</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Ask the model directly with no examples. Works best for common, well-known tasks.</div>', unsafe_allow_html=True)

    # Task selector
    task = st.selectbox(
        "Choose a task",
        ["Sentiment Analysis", "Named Entity Recognition", "Text Summarisation", "Custom Prompt"],
    )

    default_prompts = {
        "Sentiment Analysis": (
            "Classify the sentiment of the following customer review.\n"
            "Reply with only one word: Positive, Negative, or Neutral.\n\n"
            'Review: "The delivery was two days late, but the product quality is absolutely outstanding. '
            'I would order again without hesitation."'
        ),
        "Named Entity Recognition": (
            "Extract named entities from the text below.\n"
            "Return a JSON object with keys: persons, organizations, locations.\n\n"
            'Text: "Sundar Pichai announced that Google will expand its AI research center '
            'in Bengaluru, partnering with IIT Bombay and Tata Consultancy Services."'
        ),
        "Text Summarisation": (
            "Summarise the following paragraph in one sentence.\n\n"
            "Text: Large language models (LLMs) are neural networks trained on massive amounts of text data. "
            "They learn statistical patterns in language and can generate coherent, contextually relevant text. "
            "Modern LLMs like GPT-4 and Gemini use the transformer architecture, which relies on "
            "attention mechanisms to weigh the importance of different words in context. "
            "These models have demonstrated remarkable capabilities across tasks including translation, "
            "coding, reasoning, and creative writing."
        ),
        "Custom Prompt": "Write your own prompt here...",
    }

    prompt = st.text_area(
        "Prompt",
        value=default_prompts[task],
        height=160,
        label_visibility="collapsed",
    )

    tokens = count_tokens(prompt)
    st.markdown(f'<div class="token-badge">~{tokens} tokens</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([1, 5])
    with col1:
        run = st.button("▶ Run", key="zs_run")

    if run:
        if not st.session_state.api_ready:
            st.error("Please add your API key in the sidebar first.")
        else:
            with st.spinner("Calling Gemini..."):
                result = call_gemini([{"role": "user", "content": prompt}])
                st.session_state.zeroshot_result = result

    if st.session_state.zeroshot_result:
        st.markdown("**Response**")
        st.markdown(
            f'<div class="output-box">{st.session_state.zeroshot_result}</div>',
            unsafe_allow_html=True,
        )
        out_tokens = count_tokens(st.session_state.zeroshot_result)
        st.markdown(f'<div class="token-badge">Response: ~{out_tokens} tokens</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div class="lab-card">
        <div class="sec-header">How it works</div>
        <p style="color:#a0a8c0;font-size:13px;line-height:1.7;margin:0">
        Zero-shot means you give the model <strong style="color:#e8eaf6">no examples</strong> — just a task description.
        The model uses its pre-trained knowledge to figure out what to do.
        It works well for common NLP tasks (classification, extraction, summarisation)
        but can struggle with unusual formats or domain-specific tasks.
        For those, use Few-Shot instead.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# PAGE: FEW-SHOT
# ─────────────────────────────────────────────────────────
elif page == "🎯 Few-Shot":
    st.markdown('<div class="page-title">Few-Shot Prompting</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Provide 2–5 input→output examples in the prompt to teach the model your format.</div>', unsafe_allow_html=True)

    task = st.selectbox(
        "Choose a task",
        ["Support Ticket Classification", "Product Info Extraction", "Custom Few-Shot"],
    )

    default_fewshot = {
        "Support Ticket Classification": (
            "Classify each support ticket. Categories: Billing, Technical, Shipping, General\n\n"
            "Input: \"I was charged twice for my order last week.\"\n"
            "Output: Billing\n\n"
            "Input: \"My app crashes whenever I open the settings page.\"\n"
            "Output: Technical\n\n"
            "Input: \"Where is my package? It's been 10 days.\"\n"
            "Output: Shipping\n\n"
            "Now classify this:\n"
            "Input: \"I cannot log into my account after resetting my password.\"\n"
            "Output:"
        ),
        "Product Info Extraction": (
            "Extract product info from each description. Return valid JSON only.\n\n"
            'Description: "Apple iPhone 15 Pro, 256GB, Black Titanium, ₹1,34,900"\n'
            'JSON: {"brand":"Apple","model":"iPhone 15 Pro","storage":"256GB","color":"Black Titanium","price":134900}\n\n'
            'Description: "Samsung Galaxy S24, 128GB, Phantom Black, ₹79,999"\n'
            'JSON: {"brand":"Samsung","model":"Galaxy S24","storage":"128GB","color":"Phantom Black","price":79999}\n\n'
            'Now extract:\n'
            'Description: "OnePlus 12, 512GB, Silky Black, ₹64,999"\n'
            "JSON:"
        ),
        "Custom Few-Shot": (
            "Task: [describe what you want the model to do]\n\n"
            "Input: [example 1 input]\n"
            "Output: [example 1 output]\n\n"
            "Input: [example 2 input]\n"
            "Output: [example 2 output]\n\n"
            "Now do this one:\n"
            "Input: [your actual question]\n"
            "Output:"
        ),
    }

    prompt = st.text_area(
        "Few-Shot Prompt",
        value=default_fewshot[task],
        height=240,
        label_visibility="collapsed",
    )

    tokens = count_tokens(prompt)
    st.markdown(f'<div class="token-badge">~{tokens} tokens</div>', unsafe_allow_html=True)

    col1, col2 = st.columns([1, 5])
    with col1:
        run = st.button("▶ Run", key="fs_run")

    if run:
        if not st.session_state.api_ready:
            st.error("Please add your API key in the sidebar first.")
        else:
            with st.spinner("Calling Gemini..."):
                result = call_gemini([{"role": "user", "content": prompt}])
                st.session_state.fewshot_result = result

    if st.session_state.fewshot_result:
        st.markdown("**Response**")
        st.markdown(
            f'<div class="output-box">{st.session_state.fewshot_result}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("""
    <div class="lab-card">
        <div class="sec-header">How it works</div>
        <p style="color:#a0a8c0;font-size:13px;line-height:1.7;margin:0">
        Few-shot works by showing the model <strong style="color:#e8eaf6">2–5 input→output examples</strong>
        before your actual question. The model learns your desired format, categories, and style
        purely from those examples — no training or fine-tuning needed.
        Use it when zero-shot gives inconsistent formats or wrong category names.
        More examples = more consistent output, but also more tokens used.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# PAGE: CHAIN-OF-THOUGHT
# ─────────────────────────────────────────────────────────
elif page == "🧩 Chain-of-Thought":
    st.markdown('<div class="page-title">Chain-of-Thought Prompting</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Force the model to reason step by step before answering. Dramatically improves accuracy on math and logic.</div>', unsafe_allow_html=True)

    default_problem = (
        "A shop sells notebooks for ₹45 each and pens for ₹12 each.\n"
        "Rahul buys 3 notebooks and 5 pens. He pays with a ₹500 note.\n"
        "How much change does he get back?"
    )

    problem = st.text_area(
        "Problem / Question",
        value=default_problem,
        height=120,
        label_visibility="collapsed",
    )

    st.markdown("#### Side-by-side comparison")
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown('<div class="tech-badge">Without CoT</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="lab-card" style="font-size:13px;color:#6b7394">'
            'Prompt: <span style="color:#a0a8c0">"...How much change? Answer:"</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        if st.button("▶ Run without CoT", key="cot_plain"):
            if not st.session_state.api_ready:
                st.error("Add your API key first.")
            else:
                with st.spinner("Running..."):
                    p = problem + "\nAnswer:"
                    st.session_state.cot_result_plain = call_gemini([{"role": "user", "content": p}])

        if st.session_state.cot_result_plain:
            st.markdown(
                f'<div class="output-box">{st.session_state.cot_result_plain}</div>',
                unsafe_allow_html=True,
            )

    with col_b:
        st.markdown('<div class="tech-badge">With CoT</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="lab-card" style="font-size:13px;color:#6b7394">'
            'Prompt: <span style="color:#a0a8c0">"...Let\'s think step by step:"</span>'
            "</div>",
            unsafe_allow_html=True,
        )
        if st.button("▶ Run with CoT", key="cot_cot"):
            if not st.session_state.api_ready:
                st.error("Add your API key first.")
            else:
                with st.spinner("Running..."):
                    p = problem + "\nLet's think step by step:"
                    st.session_state.cot_result_cot = call_gemini([{"role": "user", "content": p}])

        if st.session_state.cot_result_cot:
            st.markdown(
                f'<div class="output-box">{st.session_state.cot_result_cot}</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")
    st.markdown("""
    <div class="lab-card">
        <div class="sec-header">Why CoT works</div>
        <p style="color:#a0a8c0;font-size:13px;line-height:1.7;margin:0">
        The phrase <strong style="color:#e8eaf6">"Let's think step by step"</strong> (or similar)
        forces the model to produce intermediate reasoning before the final answer.
        These intermediate steps act like scratch paper — the model is less likely to
        skip a calculation or make a logic error when it has to show its work.
        CoT is especially powerful for <strong style="color:#e8eaf6">arithmetic, multi-step logic,
        code debugging,</strong> and <strong style="color:#e8eaf6">word problems</strong>.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# PAGE: CHATBOT
# ─────────────────────────────────────────────────────────
elif page == "💬 Chatbot":
    st.markdown('<div class="page-title">Multi-turn Chatbot</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Conversation with persistent memory. The full history is sent to Gemini on every turn.</div>', unsafe_allow_html=True)

    SYSTEM_PROMPT = (
        "You are an expert AI/ML tutor helping a student learn about "
        "Large Language Models during their summer internship. "
        "Be concise, practical, and use Python examples when helpful. "
        "Relate everything to real-world AI/ML use cases."
    )

    # Init history with system prompt if empty
    if not st.session_state.chat_history:
        st.session_state.chat_history = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ]

    # Top controls
    col1, col2, col3 = st.columns([2, 2, 6])
    with col1:
        total_tokens = count_history_tokens(st.session_state.chat_history)
        st.markdown(
            f'<div class="token-badge">🔢 {total_tokens} tokens used</div>',
            unsafe_allow_html=True,
        )
    with col2:
        if st.button("🗑 Clear chat"):
            st.session_state.chat_history = [
                {"role": "system", "content": SYSTEM_PROMPT}
            ]
            st.rerun()

    st.markdown("---")

    # Render conversation
    display_msgs = [m for m in st.session_state.chat_history if m["role"] != "system"]

    if not display_msgs:
        st.markdown(
            '<div style="text-align:center;color:#3d4460;padding:40px 0;font-size:14px">'
            "Ask anything about LLMs, prompt engineering, transformers, RAG, fine-tuning..."
            "</div>",
            unsafe_allow_html=True,
        )
    else:
        for msg in display_msgs:
            if msg["role"] == "user":
                st.markdown(
                    f'<div class="chat-user">'
                    f'<div class="chat-role chat-role-user">You</div>'
                    f'{msg["content"]}'
                    f"</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="chat-assistant">'
                    f'<div class="chat-role chat-role-bot">Gemini</div>'
                    f'{msg["content"]}'
                    f"</div>",
                    unsafe_allow_html=True,
                )

    st.markdown("---")

    # Input form — use form to handle Enter key submission
    with st.form(key="chat_form", clear_on_submit=True):
        user_input = st.text_input(
            "Message",
            placeholder="Ask about transformers, RAG, embeddings, fine-tuning...",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Send ➤")

    if submitted and user_input.strip():
        if not st.session_state.api_ready:
            st.error("Please add your Gemini API key in the sidebar first.")
        else:
            # Add user message to history
            st.session_state.chat_history.append({
                "role": "user",
                "content": user_input.strip(),
            })
            # Call Gemini with full history
            with st.spinner("Gemini is thinking..."):
                reply = call_gemini(st.session_state.chat_history)
            # Add reply to history
            st.session_state.chat_history.append({
                "role": "assistant",
                "content": reply,
            })
            st.rerun()

    # Memory explainer
    st.markdown("""
    <div class="lab-card" style="margin-top:16px">
        <div class="sec-header">How memory works here</div>
        <p style="color:#a0a8c0;font-size:13px;line-height:1.7;margin:0">
        Every time you send a message, the <strong style="color:#e8eaf6">entire conversation history</strong>
        is sent to Gemini. The model has no memory of its own — we implement memory by
        growing a Python list and sending it in full each turn.
        The token counter above shows how much context has accumulated.
        Gemini 1.5 Flash supports up to <strong style="color:#e8eaf6">1 million tokens</strong> of context.
        </p>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# PAGE: TOKEN COUNTER
# ─────────────────────────────────────────────────────────
elif page == "🔢 Token Counter":
    st.markdown('<div class="page-title">Token Counter</div>', unsafe_allow_html=True)
    st.markdown('<div class="page-sub">Understand how LLMs tokenize text and estimate API costs before sending requests.</div>', unsafe_allow_html=True)

    text_input = st.text_area(
        "Enter any text to tokenize",
        value="Large language models process text as tokens, not words. "
              "Each token is roughly 4 characters in English. "
              "Understanding tokenization helps you manage API costs and context limits.",
        height=140,
        label_visibility="collapsed",
    )

    if text_input:
        enc = tiktoken.get_encoding("cl100k_base")
        tokens = enc.encode(text_input)
        n = len(tokens)

        # Metrics row
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Tokens", n)
        col2.metric("Characters", len(text_input))
        col3.metric("Words", len(text_input.split()))
        col4.metric("Chars/Token", f"{len(text_input)/n:.1f}" if n > 0 else "—")

        st.markdown("---")

        # Cost estimator
        st.markdown("#### API Cost Estimator")
        st.markdown(
            '<p style="color:#6b7394;font-size:13px">Based on Gemini 1.5 Flash pricing</p>',
            unsafe_allow_html=True,
        )

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("""
            <div class="lab-card">
                <div style="color:#6b7394;font-size:12px;margin-bottom:4px">INPUT COST</div>
                <div style="color:#e8eaf6;font-size:22px;font-family:'DM Mono',monospace;font-weight:500">
                    $0.000075/1K tokens
                </div>
                <div style="color:#3d4460;font-size:12px;margin-top:8px">
                    Gemini 1.5 Flash is practically free for learning
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_b:
            cost = (n / 1_000_000) * 0.075
            st.markdown(f"""
            <div class="lab-card-accent">
                <div style="color:#6b7394;font-size:12px;margin-bottom:4px">YOUR TEXT COSTS</div>
                <div style="color:#e8eaf6;font-size:22px;font-family:'DM Mono',monospace;font-weight:500">
                    ${cost:.8f}
                </div>
                <div style="color:#3d4460;font-size:12px;margin-top:8px">
                    For {n} tokens as input
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("#### Token visualisation")
        st.markdown(
            '<p style="color:#6b7394;font-size:13px">Each highlighted block = one token</p>',
            unsafe_allow_html=True,
        )

        # Show first 80 tokens as highlighted blocks
        colors = ["#1a2040", "#1e2848", "#1a2a3a", "#1a2838"]
        token_html = '<div style="line-height:2.2;font-family:DM Mono,monospace;font-size:13px">'
        for i, tok in enumerate(tokens[:80]):
            word = enc.decode([tok]).replace(" ", "·").replace("\n", "↵")
            bg = colors[i % len(colors)]
            token_html += (
                f'<span style="background:{bg};border:1px solid #2a3050;'
                f'border-radius:4px;padding:2px 5px;margin:2px;'
                f'display:inline-block;color:#7b8cde">{word}</span>'
            )
        if len(tokens) > 80:
            token_html += f'<span style="color:#3d4460;margin-left:8px">... +{len(tokens)-80} more tokens</span>'
        token_html += "</div>"
        st.markdown(token_html, unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("""
        <div class="lab-card">
            <div class="sec-header">Token rules of thumb</div>
            <table style="width:100%;font-size:13px;border-collapse:collapse">
                <tr><td style="color:#5b6ef8;padding:5px 8px;font-weight:500;width:40%">1 token</td>
                    <td style="color:#a0a8c0;padding:5px 8px">≈ 4 characters in English</td></tr>
                <tr><td style="color:#5b6ef8;padding:5px 8px;font-weight:500">100 words</td>
                    <td style="color:#a0a8c0;padding:5px 8px">≈ 75 tokens</td></tr>
                <tr><td style="color:#5b6ef8;padding:5px 8px;font-weight:500">1 page of text</td>
                    <td style="color:#a0a8c0;padding:5px 8px">≈ 500–750 tokens</td></tr>
                <tr><td style="color:#5b6ef8;padding:5px 8px;font-weight:500">Gemini 1.5 Flash limit</td>
                    <td style="color:#a0a8c0;padding:5px 8px">1,000,000 tokens (~750,000 words)</td></tr>
                <tr><td style="color:#5b6ef8;padding:5px 8px;font-weight:500">Code tokens</td>
                    <td style="color:#a0a8c0;padding:5px 8px">Denser — keywords are often single tokens</td></tr>
            </table>
        </div>
        """, unsafe_allow_html=True)
