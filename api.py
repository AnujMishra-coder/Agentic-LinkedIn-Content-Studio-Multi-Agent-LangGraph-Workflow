import uuid
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from langgraph.types import Command
from pydantic import BaseModel, Field

from workflow import graph_app

app = FastAPI(title="Multi-Agent LinkedIn Content Studio API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    topic: str = Field(..., min_length=3, max_length=500)


class ReviewRequest(BaseModel):
    thread_id: str
    decision: str = Field(..., min_length=1, max_length=1000)


class WorkflowResponse(BaseModel):
    status: str  # "awaiting_review" or "completed"
    thread_id: str
    draft: str
    ai_attempts: int
    safety_scores: dict[str, int]
    reviewer_notes: str = ""


def _format_response(thread_id: str, result: dict) -> WorkflowResponse:
    if "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        return WorkflowResponse(
            status="awaiting_review",
            thread_id=thread_id,
            draft=payload["draft"],
            ai_attempts=payload["ai_attempts"],
            safety_scores=payload["safety_scores"],
            reviewer_notes=payload.get("review_feedback", ""),
        )

    return WorkflowResponse(
        status="completed",
        thread_id=thread_id,
        draft=result["draft"],
        ai_attempts=result["attempt"],
        safety_scores=result["safety_scores"],
        reviewer_notes=result.get("review_feedback", ""),
    )


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/generate", response_model=WorkflowResponse)
def generate_post(req: GenerateRequest):
    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}

    initial_state = {
        "topic": req.topic.strip(),
        "messages": [],
        "draft": "",
        "review_feedback": "",
        "is_approved": False,
        "human_approved": False,
        "attempt": 0,
        "safety_scores": {},
    }

    try:
        result = graph_app.invoke(initial_state, config=config)
        return _format_response(thread_id, result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/review", response_model=WorkflowResponse)
def review_post(req: ReviewRequest):
    config = {"configurable": {"thread_id": req.thread_id}}
    try:
        result = graph_app.invoke(Command(resume=req.decision.strip()), config=config)
        return _format_response(req.thread_id, result)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))