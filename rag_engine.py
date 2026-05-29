import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

# Load environment variables
load_dotenv()

def main():
    print("--- The Autonomous VC Analyst: Day 2 (The Deck Reader) ---")
    
    # 1. Ingestion Pipeline
    pdf_path = input("Enter the filename of the PDF to analyze (e.g., deck.pdf): ")
    if not os.path.exists(pdf_path):
        print("File not found. Please ensure the PDF is in the same directory.")
        return

    print("Loading the PDF...")
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()
    
    # --- SAFETY CHECK 1: Did we load any pages? ---
    if not docs:
        print("Error: The loader could not find any pages in this PDF.")
        return
        
    print(f"Successfully loaded {len(docs)} pages. Chunking text...")
    
    # Apply chunking strategy
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    splits = text_splitter.split_documents(docs)

    # --- SAFETY CHECK 2: Did we extract any text? ---
    if not splits:
        print("Error: No text could be extracted from this PDF. It might be an image-based scanned document.")
        print("Please try again with a PDF that contains selectable text.")
        return

    print(f"Created {len(splits)} text chunks.")

    # 2 & 3. Local Embeddings & Storage
    print("Generating local embeddings and building Chroma database (this might take a moment)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    vectorstore = Chroma.from_documents(documents=splits, embedding=embeddings)
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # 4. Retrieval Chain Setup
    # Notice we use the 3.3 model here to avoid the deprecation error from Day 1
    llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
    
    system_prompt = (
        "You are a Venture Capital Analyst reviewing a pitch deck. "
        "Use the following pieces of retrieved context to answer the question. "
        "If you don't know the answer, say that you don't know. "
        "Keep the answer concise and always cite the specific slide/page number if available.\n\n"
        "Context: {context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])
    
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(retriever, question_answer_chain)

    print("\n--- Deck Reader is Ready! ---")
    print("Type 'exit' or 'quit' to stop.")
    
    while True:
        user_query = input("\nAsk a question about the deck (e.g., 'What is the projected CAC?'): ")
        if user_query.lower() in ['exit', 'quit']:
            break
            
        try:
            response = rag_chain.invoke({"input": user_query})
            print("\n--- Answer ---")
            print(response["answer"])
            
            print("\n--- Sources Used ---")
            for i, doc in enumerate(response["context"]):
                page_num = doc.metadata.get('page', 'Unknown Page')
                print(f"Source {i+1} (Slide {page_num + 1}): {doc.page_content[:150]}...")
                
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()