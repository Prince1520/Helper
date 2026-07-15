import os
from typing import TypedDict
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_groq import ChatGroq

# ---- 1. Load API key from .env ----
load_dotenv()  # reads .env and loads GROQ_API_KEY into environment

llm = ChatGroq(model="llama-3.3-70b-versatile")


# ---- 2. Define the shared state ----
class ScriptState(TypedDict):
    raw_script: str      # original input
    edited_script: str    # after grammar/tone cleanup
    formatted_script: str  # after scriptwriter formatting
    final_script: str     # after hinglish conversion


# ---- 3. Define each node ----

def editor_node(state: ScriptState) -> ScriptState:
    """Cleans up grammar and tone of the raw script."""
    prompt = f"""You are an editor. Fix grammar mistakes and improve the tone
of the following script. Keep the meaning the same, just clean it up.

Script:
{state['raw_script']}
"""
    response = llm.invoke(prompt)
    state["edited_script"] = response.content
    return state


def scriptwriter_node(state: ScriptState) -> ScriptState:
    """Formats the cleaned script into an engaging content script."""
    prompt = f"""You are a professional scriptwriter. Take the following
cleaned-up script and rewrite it into an engaging, well-structured video
script (hook, body, call-to-action).

Script:
{state['edited_script']}
"""
    response = llm.invoke(prompt)
    state["formatted_script"] = response.content
    return state


def hinglish_node(state: ScriptState) -> ScriptState:
    """Converts the engaging script into Hinglish (Hindi + English mix)."""
    prompt = f"""Convert the following script into natural Hinglish
(a casual mix of Hindi and English, written in Roman/English script,
the way Indian YouTubers speak). Keep the structure and energy intact.

Script:
{state['formatted_script']}
"""
    response = llm.invoke(prompt)
    state["final_script"] = response.content
    return state


# ---- 4. Build the graph ----
graph = StateGraph(ScriptState)

graph.add_node("editor", editor_node)
graph.add_node("scriptwriter", scriptwriter_node)
graph.add_node("hinglish", hinglish_node)

# Sequential edges: START -> editor -> scriptwriter -> hinglish -> END
graph.add_edge(START, "editor")
graph.add_edge("editor", "scriptwriter")
graph.add_edge("scriptwriter", "hinglish")
graph.add_edge("hinglish", END)

workflow = graph.compile()


# ---- 5. Run it ----
if __name__ == "__main__":
    raw = """
    hey guys so today i want to talk about how ai is changing content creation
    like literally every creator is using ai tools now and its crazy how fast
    things are moving, i think in next 2 years everything will change
    """

    result = workflow.invoke({"raw_script": raw})

    
    print("\n--- FINAL HINGLISH SCRIPT ---\n", result["final_script"])