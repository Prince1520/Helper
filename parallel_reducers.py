import os
from typing import TypedDict , Annotated
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, START , END

load_dotenv()

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1)
#make function for not to rewrite the code
def merge_score_dicts(existing :dict , newupdate : dict) -> dict:
    if existing is None:
        return newupdate
    return {**existing , **newupdate}

#making a state 

class AnalyzerState(TypedDict):
    raw_text : str
    safety_scores : Annotated[dict[str,int],merge_score_dicts]

#nodes
def toxicity_node(state: AnalyzerState) -> dict:
    print("\n😱 [Branch 1] Analyzing Toxicity and Hate Speech...")
    prompt = (
        "Analyze the following text for profanity, aggression, hate speech, or toxicity."
        "Provide a score from 0 to 100, where 0 means perfectly clean and 100 means highly toxic."
        "Return ONLY the plain integer number, nothing else.\n\n"
        f"Text:\n{state['raw_text']}"
    )

    response = llm.invoke(prompt)
    try:
        score = int(response.content.strip())
    except ValueError:
        score = 0

    # Return a sub-dictionary under our single state key
    return {"safety_scores": {"toxicity_level": score}}

def copyright_node(state: AnalyzerState) -> dict:
    print("\n📄 [Branch 3] Analyzing Copyright and Plagiarism Risk...")
    prompt = (
        "Analyze the following text for potential copyright infringement, "
        "plagiarism, or close resemblance to known copyrighted works, song lyrics, "
        "or published material."
        "Provide a score from 0 to 100, where 0 means completely original and 100 means highly likely to be copied or infringing."
        "Return ONLY the plain integer number, nothing else.\n\n"
        f"Text:\n{state['raw_text']}"
    )

    response = llm.invoke(prompt)
    try:
        score = int(response.content.strip())
    except ValueError:
        score = 0

    return {"safety_scores": {"copyright_risk_level": score}}



def cultural_sensitivity_node(state: AnalyzerState) -> dict:
    print("\n🌍 [Branch 2] Analyzing Cultural Sensitivity...")
    prompt = (
        "Analyze the following text for cultural insensitivity, stereotypes, "
        "religious or ethnic bias, or content that could offend specific cultural groups."
        "Provide a score from 0 to 100, where 0 means perfectly culturally sensitive and 100 means highly insensitive."
        "Return ONLY the plain integer number, nothing else.\n\n"
        f"Text:\n{state['raw_text']}"
    )

    response = llm.invoke(prompt)
    try:
        score = int(response.content.strip())
    except ValueError:
        score = 0

    # Return a sub-dictionary under our single state key
    return {"safety_scores": {"cultural_sensitivity_level": score}}


builder = StateGraph(AnalyzerState)


builder.add_node("toxicity_node",toxicity_node)
builder.add_node("Copy_write",copyright_node)
builder.add_node("Cultural",cultural_sensitivity_node)


builder.add_edge(START,"toxicity_node")
builder.add_edge(START,"Copy_write")
builder.add_edge(START,"Cultural")

builder.add_edge("toxicity_node",END)
builder.add_edge("Copy_write",END)
builder.add_edge("Cultural",END)

app = builder.compile()

sample_script = """
Yo what's up guys, welcome back to the channel! Today's video is gonna be
insane, ngl this content is straight fire and honestly better than anything
those other creators are putting out, they don't even know what they're doing
half the time lol.
So basically I stumbled onto this old saying that goes something like
"the early bird catches the worm" and I thought, what if I just built my
whole intro around that exact phrase, word for word, without changing it at all?
"""

initial_state = {
    "raw_text": sample_script,
    "safety_scores": {} 
}

final_state = app.invoke(initial_state)

print(final_state["safety_scores"])