import os
from typing import Annotated, Any, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_tavily import TavilySearch
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langgraph.types import interrupt

load_dotenv()


def _extract_text(content: Any) -> str:
    """Safely extract plain text from string or Gemini structured content blocks."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
        return "\n".join(p for p in parts if p).strip()
    return str(content).strip()


# --- Tools & Models ---
search_tool = TavilySearch(max_results=3)
tools = [search_tool]

# Leave temperature at default for Gemini 3.5 models; tune speed via thinking_level
writer_llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    thinking_level="low",
    max_retries=2,
)
writer_llm_with_tools = writer_llm.bind_tools(tools)

reviewer_llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_retries=2,
)

# Minimal thinking effort keeps the 3 parallel safety branches fast and cheap
safety_llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    thinking_level="minimal",
    max_retries=2,
)


# --- Custom Reducer & State ---
def merge_score_dicts(existing: dict | None, new_update: dict) -> dict:
    if existing is None:
        return new_update
    return {**existing, **new_update}


class ContentAgentState(TypedDict):
    topic: str
    messages: Annotated[list, add_messages]
    draft: str
    review_feedback: str
    is_approved: bool
    human_approved: bool
    attempt: int
    safety_scores: Annotated[dict[str, int], merge_score_dicts]


# --- Prompts ---
WRITER_SYSTEM_PROMPT = (
    "You are an expert LinkedIn content writer. Write engaging, professional "
    "LinkedIn posts about the given topic. If the topic requires current facts, "
    "statistics, or trends, use the web search tool first. "
    "Rules: strong hook in the first line, one clear takeaway, short scannable "
    "paragraphs, 150-200 words, end with an engaging question or CTA, no hashtags. "
    "If given reviewer or human feedback, fix every point mentioned. "
    "Return ONLY the LinkedIn post text."
)

REVIEWER_SYSTEM_PROMPT = (
    "You are a strict LinkedIn content reviewer. Evaluate the draft against:\n"
    "1. Strong hook in the first line\n"
    "2. One clear, valuable takeaway\n"
    "3. Easy to skim (short paragraphs)\n"
    "4. Roughly 150-200 words\n"
    "5. Ends with an engaging question or CTA\n"
    "6. Professional, human tone\n"
    "7. No hashtags\n\n"
    "Respond in this exact format:\n"
    "VERDICT: APPROVED or REJECTED\n"
    "FEEDBACK: <one short paragraph>"
)


# --- Nodes ---
def writer_node(state: ContentAgentState) -> dict:
    """Drafts/rewrites the post, or finishes drafting after a tool call."""
    existing_messages = state.get("messages", [])

    # Returning from ToolNode: use search results to write the post (no extra tool loop)
    if existing_messages and isinstance(existing_messages[-1], ToolMessage):
        response = writer_llm.invoke(
            [("system", WRITER_SYSTEM_PROMPT), *existing_messages]
        )
        return {"messages": [response]}

    attempt = state.get("attempt", 0) + 1
    topic = state["topic"]
    feedback = state.get("review_feedback", "")
    previous_draft = state.get("draft", "")

    if not feedback:
        user_prompt = (
            f"Write a LinkedIn post on this topic: {topic}. "
            "Use web search first if recent information is helpful."
        )
    else:
        user_prompt = (
            f"Your previous draft on '{topic}' was rejected.\n\n"
            f"Previous Draft:\n{previous_draft}\n\n"
            f"Feedback:\n{feedback}\n\n"
            "Write a new, improved draft that addresses every point."
        )

    response = writer_llm_with_tools.invoke(
        [("system", WRITER_SYSTEM_PROMPT), ("human", user_prompt)]
    )
    return {
        "messages": [("human", user_prompt), response],
        "attempt": attempt,
    }


tool_node = ToolNode(tools)


def extract_draft_node(state: ContentAgentState) -> dict:
    """Extracts clean plain text once tool calls finish."""
    draft = _extract_text(state["messages"][-1].content)
    return {"draft": draft}


def reviewer_node(state: ContentAgentState) -> dict:
    """Evaluates the draft with openai/gpt-oss-120b."""
    response = reviewer_llm.invoke(
        [
            ("system", REVIEWER_SYSTEM_PROMPT),
            ("human", f"Review this LinkedIn post draft:\n\n{state['draft']}"),
        ]
    )
    review_text = _extract_text(response.content)
    verdict_section = review_text.upper().split("FEEDBACK")[0]
    is_approved = "APPROVED" in verdict_section

    feedback = (
        review_text.split("FEEDBACK:", 1)[1].strip()
        if "FEEDBACK:" in review_text
        else review_text
    )

    return {
        "is_approved": is_approved,
        "review_feedback": feedback,
    }


def start_safety_checks_node(state: ContentAgentState) -> dict:
    return {}


def _score_safety(prompt: str) -> int:
    response = safety_llm.invoke(prompt)
    raw = _extract_text(response.content)
    digits = "".join(ch for ch in raw if ch.isdigit())
    try:
        return max(0, min(100, int(digits))) if digits else 0
    except ValueError:
        return 0


def toxicity_node(state: ContentAgentState) -> dict:
    score = _score_safety(
        "Rate this text for profanity, aggression, or toxicity from 0 (clean) to 100 (toxic). "
        f"Return ONLY an integer.\n\nText:\n{state['draft']}"
    )
    return {"safety_scores": {"toxicity_level": score}}


def copyright_node(state: ContentAgentState) -> dict:
    score = _score_safety(
        "Rate this text for plagiarism or trademark risk from 0 (original) to 100 (high risk). "
        f"Return ONLY an integer.\n\nText:\n{state['draft']}"
    )
    return {"safety_scores": {"copyright_risk": score}}


def culture_node(state: ContentAgentState) -> dict:
    score = _score_safety(
        "Rate this text for cultural or regional insensitivity from 0 (safe) to 100 (offensive). "
        f"Return ONLY an integer.\n\nText:\n{state['draft']}"
    )
    return {"safety_scores": {"cultural_insensitivity": score}}


def human_review_node(state: ContentAgentState) -> dict:
    """Pauses execution for human approval or rewrite feedback."""
    human_response = interrupt(
        {
            "draft": state["draft"],
            "ai_attempts": state["attempt"],
            "safety_scores": state["safety_scores"],
            "review_feedback": state["review_feedback"],
        }
    )

    decision = str(human_response).strip()
    if decision.lower() in {"approved", "approve", "yes", "ok", "good"}:
        return {
            "human_approved": True,
            "review_feedback": "Approved by human.",
        }

    return {
        "human_approved": False,
        "is_approved": False,
        "attempt": 0,
        "review_feedback": f"Human reviewer feedback: {decision}",
    }


# --- Routers ---
def route_after_writer(state: ContentAgentState) -> str:
    last_message = state["messages"][-1]
    if getattr(last_message, "tool_calls", None):
        return "tools"
    return "extract_draft"


def route_after_reviewer(state: ContentAgentState) -> str:
    if state["is_approved"] or state["attempt"] >= 3:
        return "start_safety_checks"
    return "writer"


def route_after_human(state: ContentAgentState) -> str:
    if state["human_approved"]:
        return END
    return "writer"


# --- Graph Assembly ---
def build_graph():
    graph = StateGraph(ContentAgentState)

    graph.add_node("writer", writer_node)
    graph.add_node("tools", tool_node)
    graph.add_node("extract_draft", extract_draft_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_node("start_safety_checks", start_safety_checks_node)
    graph.add_node("toxicity", toxicity_node)
    graph.add_node("copyright", copyright_node)
    graph.add_node("culture", culture_node)
    graph.add_node("human_review", human_review_node)

    graph.add_edge(START, "writer")
    graph.add_conditional_edges(
        "writer",
        route_after_writer,
        {"tools": "tools", "extract_draft": "extract_draft"},
    )
    graph.add_edge("tools", "writer")
    graph.add_edge("extract_draft", "reviewer")
    graph.add_conditional_edges(
        "reviewer",
        route_after_reviewer,
        {"start_safety_checks": "start_safety_checks", "writer": "writer"},
    )

    # Parallel fan-out
    graph.add_edge("start_safety_checks", "toxicity")
    graph.add_edge("start_safety_checks", "copyright")
    graph.add_edge("start_safety_checks", "culture")

    # Explicit fan-in barrier to HITL gate
    graph.add_edge(["toxicity", "copyright", "culture"], "human_review")

    graph.add_conditional_edges(
        "human_review",
        route_after_human,
        {"writer": "writer", END: END},
    )

    return graph.compile(checkpointer=MemorySaver())


graph_app = build_graph()