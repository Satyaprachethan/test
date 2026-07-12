"""Persona Clone — Web API."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from engine import build_persona, load_json
from llm_clone import generate_natural_response, detect_llm_mode

app = FastAPI(title="Persona Clone", version="1.0.0")
STATIC = Path(__file__).parent / "static"


class AssessmentRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    mcq: dict[str, str]
    open: dict[str, str]


class ChatRequest(BaseModel):
    system_prompt: str = Field(min_length=10)
    message: str = Field(min_length=1, max_length=2000)
    name: str = "User"


@app.get("/api/questions")
def get_questions():
    return load_json("questions.json")


@app.get("/api/status")
def status():
    mode = detect_llm_mode()
    labels = {
        "openai": "OpenAI — natural LLM responses",
        "ollama": "Ollama (local) — natural LLM responses",
        "template": "Template fallback — add OpenAI key or start Ollama for natural voice",
    }
    return {"llm_mode": mode, "label": labels.get(mode, mode), "natural": mode != "template"}


@app.post("/api/assess")
def assess(req: AssessmentRequest):
    mcq = {k.upper(): v.upper() for k, v in req.mcq.items()}
    open_answers = {k.upper(): v.strip() for k, v in req.open.items()}
    result = build_persona(req.name.strip(), mcq, open_answers)
    return result


@app.post("/api/chat")
def chat(req: ChatRequest):
    fallback = f"Hey — I'd need to think about that more. What's the context?"
    text, mode = generate_natural_response(
        req.system_prompt,
        req.message,
        fallback=fallback,
    )
    return {"reply": text, "mode": mode}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
