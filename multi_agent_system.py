import os
from typing import List, TypedDict, Literal
from dotenv import load_dotenv

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# ==========================================
# 1. State Definition
# ==========================================
class AgentState(TypedDict):
    question: str
    context: str
    memo: str
    critique: str
    revision_count: int

# ==========================================
# 2. Setup Tools (From Day 3)
# ==========================================
llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
search = DuckDuckGoSearchRun()

def get_context(query, pdf_path="sample_deck.pdf"):
    """Quick helper to gather data from PDF and Web for the Analyst."""
    # PDF Logic
    loader = PyPDFLoader(pdf_path)
    splits = RecursiveCharacterTextSplitter(chunk_size=1000).split_documents(loader.load())
    vectorstore = Chroma.from_documents(documents=splits, embedding=HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"))
    pdf_docs = vectorstore.as_retriever().invoke(query)
    
    # Web Logic
    web_data = search.invoke(query)
    
    combined = "\n".join([d.page_content for d in pdf_docs]) + "\n" + web_data
    return combined

# ==========================================
# 3. Agent Nodes
# ==========================================

def analyst_node(state: AgentState):
    """The Analyst: Drafts or revises the Investment Memo."""
    print(f"--- [NODE] ANALYST (Revision {state['revision_count']}) ---")
    
    prompt = f"""
    You are a neutral VC Analyst. Your job is to draft a professional Investment Memo.
    
    CONTEXT: {state['context']}
    QUESTION: {state['question']}
    PREVIOUS CRITIQUE: {state.get('critique', 'None')}
    
    If there is a critique, revise the memo to address all points.
    Return only the memo text.
    """
    
    response = llm.invoke(prompt)
    return {"memo": response.content, "revision_count": state['revision_count'] + 1}

def risk_manager_node(state: AgentState):
    """The Risk Manager: Critiques the memo for fallacies and missing data."""
    print("--- [NODE] RISK MANAGER CRITIQUE ---")
    
    prompt = f"""
    You are a Skeptical Risk Manager. Aggressively critique this Investment Memo.
    Identify missing sources, logical fallacies, or over-optimistic claims.
    
    MEMO: {state['memo']}
    
    If the memo is perfect and addresses everything, say 'APPROVED'. 
    Otherwise, provide a bulleted list of improvements.
    """
    
    response = llm.invoke(prompt)
    return {"critique": response.content}

# ==========================================
# 4. Routing & Human-in-the-Loop
# ==========================================

def should_continue(state: AgentState) -> Literal["analyst", "end"]:
    """Conditional logic to decide if more revisions are needed."""
    if "APPROVED" in state['critique'] or state['revision_count'] > 3:
        return "end"
    
    # Human-in-the-loop: Optional breakpoint
    user_input = input("\nRisk Manager has feedback. Let Analyst revise? (y/n): ")
    if user_input.lower() != 'y':
        return "end"
        
    return "analyst"

# ==========================================
# 5. Build Graph
# ==========================================
workflow = StateGraph(AgentState)

workflow.add_node("analyst", analyst_node)
workflow.add_node("risk_manager", risk_manager_node)

workflow.add_edge(START, "analyst")
workflow.add_edge("analyst", "risk_manager")

workflow.add_conditional_edges(
    "risk_manager",
    should_continue,
    {
        "analyst": "analyst",
        "end": END
    }
)

app = workflow.compile(checkpointer=MemorySaver())

# ==========================================
# 6. Main Execution
# ==========================================
def main():
    print("--- Day 4: The Investment Committee ---")
    pdf_file = input("Enter PDF filename (e.g. deck.pdf): ")
    query = input("What company/deal are we analyzing? ")
    
    print("\nGathering initial data...")
    context = get_context(query, pdf_file)
    
    initial_state = {
        "question": query,
        "context": context,
        "revision_count": 0,
        "memo": "",
        "critique": ""
    }
    
    config = {"configurable": {"thread_id": "committee_1"}}
    
    # Run the loop
    final_state = app.invoke(initial_state, config=config)
    
    print("\n" + "="*30)
    print("FINAL INVESTMENT MEMO")
    print("="*30)
    print(final_state["memo"])

if __name__ == "__main__":
    main()