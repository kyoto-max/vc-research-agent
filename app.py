import os
import shutil
from typing import List, TypedDict
import chainlit as cl
from dotenv import load_dotenv

# LangChain & LangGraph imports
from langchain_core.documents import Document
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# --- 1. Graph State Definition ---
class GraphState(TypedDict):
    question: str
    documents: List[Document]
    generation: str

# --- 2. Helper function to initialize tools after PDF upload ---
def setup_graph_tools(pdf_path):
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    web_search_tool = DuckDuckGoSearchRun()
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    
    return retriever, web_search_tool, llm

# --- 3. Graph Node Functions ---
def retrieve_node(state: GraphState):
    retriever = cl.user_session.get("retriever")
    documents = retriever.invoke(state["question"])
    return {"documents": documents}

def web_search_node(state: GraphState):
    web_search_tool = cl.user_session.get("web_tool")
    web_results = web_search_tool.invoke({"query": state["question"]})
    web_doc = Document(page_content=web_results, metadata={"source": "web"})
    
    docs = state.get("documents", [])
    docs.append(web_doc)
    return {"documents": docs}

def generate_node(state: GraphState):
    llm = cl.user_session.get("llm")
    context = "\n\n".join([d.page_content for d in state["documents"]])
    prompt = f"Context: {context}\n\nQuestion: {state['question']}\n\nAnswer concisely:"
    response = llm.invoke(prompt)
    return {"generation": response.content}

def decide_to_generate(state: GraphState):
    llm = cl.user_session.get("llm")
    if not state["documents"]: return "web_search"
    
    context = " ".join([d.page_content for d in state["documents"]])
    eval_prompt = f"Is this text relevant to '{state['question']}'? Answer ONLY 'yes' or 'no':\n\n{context}"
    decision = llm.invoke(eval_prompt).content.strip().lower()
    
    return "generate" if "yes" in decision else "web_search"

# --- 4. Building the Graph ---
workflow = StateGraph(GraphState)
workflow.add_node("retrieve", retrieve_node)
workflow.add_node("web_search", web_search_node)
workflow.add_node("generate", generate_node)
workflow.add_edge(START, "retrieve")
workflow.add_conditional_edges("retrieve", decide_to_generate, {"generate": "generate", "web_search": "web_search"})
workflow.add_edge("web_search", "generate")
workflow.add_edge("generate", END)

app_graph = workflow.compile(checkpointer=MemorySaver())

# --- 5. Chainlit UI Logic ---
@cl.on_chat_start
async def start():
    files = await cl.AskFileMessage(
        content="Upload a PDF for the Researcher Graph to analyze.",
        accept=["application/pdf"]
    ).send()

    if files:
        pdf_file = files[0]
        shutil.copy(pdf_file.path, "temp_deck.pdf")
        
        msg = cl.Message(content=f"Processing '{pdf_file.name}' and initializing tools...")
        await msg.send()
        
        # Initialize and store tools in session
        retriever, web_tool, llm = setup_graph_tools("temp_deck.pdf")
        cl.user_session.set("retriever", retriever)
        cl.user_session.set("web_tool", web_tool)
        cl.user_session.set("llm", llm)
        
        msg.content = "System Ready! Ask me anything about the PDF or the world."
        await msg.update()

@cl.on_message
async def main(message: cl.Message):
    config = {"configurable": {"thread_id": cl.user_session.get("id")}}
    
    # Run the Day 3 Graph
    final_state = app_graph.invoke({"question": message.content}, config=config)
    
    await cl.Message(content=final_state["generation"]).send()