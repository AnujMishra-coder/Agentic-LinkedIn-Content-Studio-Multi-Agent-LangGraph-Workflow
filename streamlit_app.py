import html
import os
import uuid
import streamlit as st
from dotenv import find_dotenv, load_dotenv
from langgraph.types import Command
from streamlit.errors import StreamlitSecretNotFoundError

# 1. Load local .env (searches current and parent folders)
load_dotenv(find_dotenv())

# 2. Load Streamlit Cloud secrets when deployed (ignored locally if no secrets.toml)
try:
    for key in ("GOOGLE_API_KEY", "GROQ_API_KEY", "TAVILY_API_KEY"):
        if key in st.secrets and not os.getenv(key):
            os.environ[key] = st.secrets[key]
except StreamlitSecretNotFoundError:
    pass

from workflow import graph_app

# --- Page Config ---
st.set_page_config(
    page_title="Agentic LinkedIn Studio",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom Styling (Dark & Light Mode Friendly) ---
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.8rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }
        .hero-box {
            background: linear-gradient(135deg, rgba(37, 99, 235, 0.14), rgba(124, 58, 237, 0.14));
            border: 1px solid rgba(124, 58, 237, 0.28);
            border-radius: 16px;
            padding: 1.4rem 1.6rem;
            margin-bottom: 1.4rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 700;
            margin: 0 0 0.35rem 0;
            letter-spacing: -0.02em;
        }
        .hero-sub {
            font-size: 0.95rem;
            opacity: 0.85;
            margin: 0 0 0.85rem 0;
        }
        .pill-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
        }
        .pill {
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            background: rgba(99, 102, 241, 0.15);
            border: 1px solid rgba(99, 102, 241, 0.35);
        }
        .linkedin-card {
            background: rgba(128, 128, 128, 0.06);
            border: 1px solid rgba(128, 128, 128, 0.24);
            border-radius: 14px;
            padding: 1.35rem 1.45rem;
            box-shadow: 0 6px 22px rgba(0, 0, 0, 0.08);
        }
        .li-header {
            display: flex;
            align-items: center;
            gap: 0.75rem;
            margin-bottom: 1rem;
        }
        .li-avatar {
            width: 44px;
            height: 44px;
            border-radius: 50%;
            background: linear-gradient(135deg, #2563eb, #7c3aed);
            color: white;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 700;
            font-size: 1rem;
        }
        .li-name {
            font-weight: 700;
            font-size: 0.96rem;
            line-height: 1.2;
        }
        .li-meta {
            font-size: 0.78rem;
            opacity: 0.68;
        }
        .li-body {
            font-size: 0.96rem;
            line-height: 1.62;
            white-space: pre-wrap;
            margin-bottom: 1rem;
        }
        .li-footer {
            display: flex;
            justify-content: space-between;
            border-top: 1px solid rgba(128, 128, 128, 0.2);
            padding-top: 0.75rem;
            font-size: 0.82rem;
            opacity: 0.7;
        }
        .status-badge {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 600;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.7rem;
        }
        .badge-pending {
            background: rgba(245, 158, 11, 0.16);
            border: 1px solid rgba(245, 158, 11, 0.45);
            color: #f59e0b;
        }
        .badge-approved {
            background: rgba(16, 185, 129, 0.16);
            border: 1px solid rgba(16, 185, 129, 0.45);
            color: #10b981;
        }
        .safety-card {
            background: rgba(128, 128, 128, 0.06);
            border: 1px solid rgba(128, 128, 128, 0.2);
            border-radius: 12px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.75rem;
        }
        .safety-row {
            display: flex;
            justify-content: space-between;
            font-size: 0.88rem;
            font-weight: 600;
            margin-bottom: 0.35rem;
        }
        .bar-bg {
            width: 100%;
            height: 7px;
            border-radius: 999px;
            background: rgba(128, 128, 128, 0.2);
            overflow: hidden;
        }
        .bar-fill {
            height: 100%;
            border-radius: 999px;
        }
        .step-box {
            border-left: 2px solid rgba(99, 102, 241, 0.55);
            padding-left: 0.75rem;
            margin: 0.55rem 0;
            font-size: 0.84rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Session State ---
for key, default in (
    ("thread_id", None),
    ("result", None),
    ("revision", 0),
    ("topic_input", ""),
):
    if key not in st.session_state:
        st.session_state[key] = default


def set_sample_topic(sample: str):
    st.session_state.topic_input = sample


def reset_session():
    st.session_state.thread_id = None
    st.session_state.result = None
    st.session_state.revision += 1
    st.session_state.topic_input = ""


def render_safety_meter(label: str, score: int):
    if score <= 20:
        color, tag = "#10b981", "Low Risk"
    elif score <= 50:
        color, tag = "#f59e0b", "Moderate"
    else:
        color, tag = "#ef4444", "High Risk"

    width = max(4, min(100, int(score)))
    st.markdown(
        f"""
        <div class="safety-card">
            <div class="safety-row">
                <span>{label}</span>
                <span style="color:{color};">{score}/100 · {tag}</span>
            </div>
            <div class="bar-bg">
                <div class="bar-fill" style="width:{width}%; background:{color};"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_linkedin_preview(draft: str, is_paused: bool):
    safe_text = html.escape(draft).replace("\n", "<br>")
    words = len(draft.split())
    badge_cls = "badge-pending" if is_paused else "badge-approved"
    badge_txt = "⏸ Awaiting Human Approval" if is_paused else "✓ Approved & Ready to Publish"

    st.markdown(
        f'<span class="status-badge {badge_cls}">{badge_txt}</span>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
        <div class="linkedin-card">
            <div class="li-header">
                <div class="li-avatar">AI</div>
                <div>
                    <div class="li-name">Your LinkedIn Profile</div>
                    <div class="li-meta">AI Engineer • Just now • 🌐 {words} words</div>
                </div>
            </div>
            <div class="li-body">{safe_text}</div>
            <div class="li-footer">
                <span>👍 Like</span>
                <span>💬 Comment</span>
                <span>🔁 Repost</span>
                <span>📤 Send</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --- Sidebar ---
with st.sidebar:
    st.markdown("### ⚙️ Agent Pipeline")
    st.markdown(
        """
        <div class="step-box"><b>1. Writer + Tavily Search</b><br/>Gemini 3.5 Flash drafts with live web context.</div>
        <div class="step-box"><b>2. Cyclic AI Reviewer</b><br/>Groq GPT-OSS-120B critiques & loops up to 3×.</div>
        <div class="step-box"><b>3. Parallel Safety Fan-Out</b><br/>Toxicity, copyright & culture run concurrently.</div>
        <div class="step-box"><b>4. Human-in-the-Loop Gate</b><br/>LangGraph checkpoint pauses for your decision.</div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()
    st.markdown("### 💡 Quick Demo Topics")
    samples = [
        "Why tool-calling AI agents need human-in-the-loop guardrails",
        "RAG vs Long-Context LLMs in production engineering",
        "Lessons learned deploying multi-agent workflows on free-tier cloud",
    ]
    for idx, sample in enumerate(samples):
        st.button(
            sample,
            key=f"sample_{idx}",
            on_click=set_sample_topic,
            args=(sample,),
        )

    if st.session_state.thread_id:
        st.divider()
        st.caption(f"Session Thread: `{st.session_state.thread_id[:8]}…`")
        st.button("🔄 Start New Post", on_click=reset_session)

# --- Hero Header ---
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-title">✨ Agentic LinkedIn Content Studio</div>
        <div class="hero-sub">
            Stateful multi-agent drafting with live web research, self-reflection critique,
            parallel compliance checks, and human-in-the-loop approval.
        </div>
        <div class="pill-row">
            <span class="pill">LangGraph StateGraph</span>
            <span class="pill">Gemini 3.5 Flash</span>
            <span class="pill">Groq GPT-OSS-120B</span>
            <span class="pill">Tavily Web Search</span>
            <span class="pill">HITL Checkpointing</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Topic Input Row ---
input_col, btn_col = st.columns([4.2, 1], vertical_alignment="bottom")
with input_col:
    topic = st.text_input(
        "What do you want to write about?",
        key="topic_input",
        placeholder="e.g., Why RAG alone isn't enough for enterprise AI agents",
    )
with btn_col:
    generate_clicked = st.button(
        "🚀 Generate",
        type="primary",
        disabled=not topic.strip(),
    )

if generate_clicked:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.revision += 1
    config = {"configurable": {"thread_id": st.session_state.thread_id}}
    initial_state = {
        "topic": topic.strip(),
        "messages": [],
        "draft": "",
        "review_feedback": "",
        "is_approved": False,
        "human_approved": False,
        "attempt": 0,
        "safety_scores": {},
    }
    with st.status("Running multi-agent LangGraph pipeline...", expanded=True) as status:
        st.write("🔎 Searching live context & drafting with Gemini 3.5 Flash...")
        st.write("🧐 Running editorial critique loop with Groq GPT-OSS-120B...")
        st.write("🛡️ Executing parallel toxicity, copyright & cultural safety checks...")
        try:
            st.session_state.result = graph_app.invoke(initial_state, config=config)
            status.update(label="Draft ready for your review!", state="complete", expanded=False)
        except Exception as exc:
            status.update(label="Pipeline failed", state="error", expanded=True)
            st.error(f"Generation failed: {exc}")

# --- Output Workspace ---
result = st.session_state.result

if result:
    is_paused = "__interrupt__" in result
    payload = result["__interrupt__"][0].value if is_paused else result

    draft = payload["draft"]
    attempts = payload.get("ai_attempts", payload.get("attempt", 1))
    scores = payload.get("safety_scores", {})
    notes = payload.get("review_feedback", "")

    left_col, right_col = st.columns([1.65, 1], gap="large")

    # Left: LinkedIn Preview + Copy + HITL Controls
    with left_col:
        tab_preview, tab_copy = st.tabs(["👀 LinkedIn Preview", "📋 Copy Plain Text"])

        with tab_preview:
            render_linkedin_preview(draft, is_paused)

        with tab_copy:
            st.code(draft, language=None)
            st.download_button(
                "⬇️ Download as .txt",
                data=draft,
                file_name="linkedin_post.txt",
                mime="text/plain",
            )

        st.markdown("")
        if is_paused:
            with st.container(border=True):
                st.markdown("#### 🧑‍💻 Human-in-the-Loop Decision")
                feedback = st.text_area(
                    "Request specific edits (leave blank if approving)",
                    placeholder="e.g., Make the opening hook punchier, cut 30 words, and add a concrete metric.",
                    height=95,
                    key=f"feedback_{st.session_state.thread_id}_{st.session_state.revision}",
                )

                act1, act2 = st.columns(2)
                config = {"configurable": {"thread_id": st.session_state.thread_id}}

                with act1:
                    if st.button("✅ Approve & Finalize", type="primary"):
                        with st.spinner("Finalizing checkpoint..."):
                            try:
                                st.session_state.result = graph_app.invoke(
                                    Command(resume="approved"), config=config
                                )
                                st.session_state.revision += 1
                                st.rerun()
                            except Exception as exc:
                                st.error(f"Approval failed: {exc}")

                with act2:
                    if st.button("✍️ Request Rewrite", disabled=not feedback.strip()):
                        with st.status("Rewriting with your feedback...", expanded=True) as status:
                            st.write("🔄 Resuming LangGraph checkpoint from human interrupt...")
                            st.write("🧐 Re-running AI review & parallel safety checks...")
                            try:
                                st.session_state.result = graph_app.invoke(
                                    Command(resume=feedback.strip()), config=config
                                )
                                st.session_state.revision += 1
                                status.update(label="Updated draft ready!", state="complete", expanded=False)
                                st.rerun()
                            except Exception as exc:
                                status.update(label="Rewrite failed", state="error")
                                st.error(f"Rewrite failed: {exc}")
        else:
            st.success("Workflow completed and checkpoint finalized. Switch to **Copy Plain Text** to grab your post.")

    # Right: Telemetry, Safety Gauges, Reviewer Notes
    with right_col:
        st.markdown("#### 📊 Agent Telemetry")
        m1, m2 = st.columns(2)
        m1.metric("AI Review Loops", f"{attempts} / 3")
        m2.metric("Word Count", len(draft.split()))

        st.markdown("#### 🛡️ Parallel Safety Guardrails")
        render_safety_meter("Toxicity & Tone", scores.get("toxicity_level", 0))
        render_safety_meter("Copyright & Originality", scores.get("copyright_risk", 0))
        render_safety_meter("Cultural Sensitivity", scores.get("cultural_insensitivity", 0))

        if notes:
            with st.expander("📝 AI Reviewer Critique", expanded=True):
                st.write(notes)
                