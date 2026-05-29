import os
from typing import List, TypedDict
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
from langgraph.checkpoint.memory import MemorySaver # Fix for "No checkpointer set"

load_dotenv()

# ==========================================
# 1. State Definition (Day 3 Objective)
# ==========================================
# Defining a TypedDict state object to pass data between nodes [cite: 47]
class GraphState(TypedDict):
    question: str
    documents: List[Document]
    generation: str

# ==========================================
# 2. Setup Vector Store & Tools
# ==========================================
def initialize_tools():
    # Fix for "File path deck.pdf is not a valid file"
    pdf_path = input("Enter the filename of the PDF to analyze (e.g., deck.pdf): ")
    if not os.path.exists(pdf_path):
        print(f"Error: Could not find '{pdf_path}'.")
        exit()

    print(f"Initializing Local Database from '{pdf_path}'...")
    loader = PyPDFLoader(pdf_path) # [cite: 33]
    docs = loader.load()
    
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200) # [cite: 30]
    splits = text_splitter.split_documents(docs)

    # Local Embeddings & Storage [cite: 34, 35]
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    web_search_tool = DuckDuckGoSearchRun() # [cite: 50]
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0) # [cite: 19]
    
    return retriever, web_search_tool, llm

retriever, web_search_tool, llm = initialize_tools()

# ==========================================
# 3. Node Logic [cite: 48]
# ==========================================
def retrieve_node(state: GraphState):
    """Node A: Queries the local Vector Store[cite: 49]."""
    print("--- [NODE] RETRIEVING FROM PDF ---")
    question = state["question"]
    documents = retriever.invoke(question)
    return {"documents": documents}

def web_search_node(state: GraphState):
    """Node B: Queries DuckDuckGo[cite: 50]."""
    print("--- [NODE] SEARCHING THE WEB ---")
    question = state["question"]
    documents = state.get("documents", [])
    
    web_results = web_search_tool.invoke({"query": question})
    web_doc = Document(page_content=web_results, metadata={"source": "duckduckgo"})
    
    documents.append(web_doc)
    return {"documents": documents}

def generate_node(state: GraphState):
    """Generates final answer from all gathered documents."""
    print("--- [NODE] GENERATING FINAL ANSWER ---")
    context = "\n\n".join([d.page_content for d in state["documents"]])
    prompt = f"Context: {context}\n\nQuestion: {state['question']}\n\nAnswer concisely:"
    response = llm.invoke(prompt)
    return {"generation": response.content}

# ==========================================
# 4. Routing Logic (Conditional Edge) [cite: 44, 51]
# ==========================================
def decide_to_generate(state: GraphState):
    """Checks confidence of the Retrieval Node[cite: 51]."""
    print("--- [ROUTER] EVALUATING RELEVANCE ---")
    question = state["question"]
    documents = state["documents"]
    
    if not documents:
        return "web_search"
        
    context = " ".join([d.page_content for d in documents])
    eval_prompt = f"Is this text relevant to the question '{question}'? Answer ONLY 'yes' or 'no':\n\n{context}"
    
    decision = llm.invoke(eval_prompt).content.strip().lower()
    
    if "yes" in decision:
        return "generate"
    else:
        # Route to web search if confidence is low [cite: 52]
        print("--- [ROUTER] PDF INSUFFICIENT. ROUTING TO WEB ---")
        return "web_search"

# ==========================================
# 5. Build the LangGraph [cite: 43]
# ==========================================
workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("web_search", web_search_node)
workflow.add_node("generate", generate_node)

workflow.add_edge(START, "retrieve")
workflow.add_conditional_edges(
    "retrieve",
    decide_to_generate,
    {
        "generate": "generate",
        "web_search": "web_search"
    }
)
workflow.add_edge("web_search", "generate")
workflow.add_edge("generate", END)

# Adding Checkpointer to fix "No checkpointer set" error [cite: 62]
memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

# ==========================================
# 6. Execution Loop
# ==========================================
def main():
    print("\n--- Day 3: The Researcher Graph ---")
    config = {"configurable": {"thread_id": "analyst_v1"}}
    
    while True:
        user_query = input("\nAsk a question: ")
        if user_query.lower() in ['exit', 'quit']: break
            
        try:
            # Stream the graph execution to see node transitions
            for output in app.stream({"question": user_query}, config=config):
                pass
            
            final_state = app.get_state(config)
            print("\n--- Final Answer ---")
            print(final_state.values["generation"])
                
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()