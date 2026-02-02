from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

load_dotenv()

app = FastAPI(title="LangChain Research Chat")

app.mount("/static", StaticFiles(directory="static"), name="static")

@app.get("/")
def home():
    return FileResponse("static/index.html")

# ---- API schema ----
class ChatMessage(BaseModel):
    role: str   # "system" | "user" | "assistant"
    content: str

class ChatRequest(BaseModel):
    messages: list[ChatMessage]
    pinned: list[ChatMessage] = []
    mode: str = "research"  # "chat" | "research" | "code"

model = ChatOpenAI()

def to_lc_message(m: ChatMessage):
    if m.role == "system":
        return SystemMessage(content=m.content)
    if m.role == "user":
        return HumanMessage(content=m.content)
    if m.role == "assistant":
        return AIMessage(content=m.content)
    return HumanMessage(content=m.content)

def mode_system_prompt(mode: str) -> str:
    mode = (mode or "research").lower()
    if mode == "code":
        return (
            "You are a coding assistant. Produce correct, runnable code. "
            "Be concise. Include brief comments only when necessary. "
            "If requirements are ambiguous, make reasonable assumptions and state them in 1-2 lines."
        )
    if mode == "chat":
        return "You are a helpful AI assistant."
    # research (default)
    return (
        "You are a research assistant. Be precise and structured.\n"
        "- Ask 1 clarifying question only if essential; otherwise proceed with best assumptions.\n"
        "- Use headings/bullets, define terms, and give step-by-step reasoning.\n"
        "- When you cite facts, mention what evidence would support them; avoid making up sources.\n"
        "- End with: (a) key takeaways, (b) suggested next experiments/reading."
    )

@app.post("/api/chat")
def chat(req: ChatRequest):
    # Build conversation:
    # 1) System prompt from mode
    # 2) Pinned messages (persisted memory)
    # 3) Recent messages
    sys = SystemMessage(content=mode_system_prompt(req.mode))

    pinned_lc = [to_lc_message(m) for m in (req.pinned or []) if m.role in ("system","user","assistant")]
    recent_lc = [to_lc_message(m) for m in (req.messages or []) if m.role in ("system","user","assistant")]

    # Avoid duplicating system messages from client: keep only our mode system message
    recent_lc = [m for m in recent_lc if not isinstance(m, SystemMessage)]

    history = [sys] + pinned_lc + recent_lc

    result = model.invoke(history)
    return {"role": "assistant", "content": result.content}
