import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_core.tools import tool

# The new unified standard for Agent creation in LangChain v1.0+
from langchain.agents import create_agent

# Load environment variables
load_dotenv()

# 1. Environment Setup: Using the new Llama 3.3 model
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0
)

# 2. Tool Creation
search_tool = DuckDuckGoSearchRun()

@tool
def calculate_growth(current_value: float, previous_value: float) -> str:
    """Calculates the percentage growth metric between two financial values."""
    if previous_value == 0:
        return "Cannot calculate growth from a zero base."
    growth = ((current_value - previous_value) / previous_value) * 100
    return f"The growth rate is {growth:.2f}%"

tools = [search_tool, calculate_growth]

# 3. Agent Setup 
# create_agent is built on LangGraph but provides a simplified API.
# It automatically handles the reasoning loop and tool binding.
agent_executor = create_agent(llm, tools=tools)

def main():
    print("--- The Autonomous VC Analyst: Day 1 ---")
    company_name = input("Enter a company name to research: ")
    
    # System instructions are now passed directly into the message list
    system_prompt = (
        "You are a financial analyst fact-checker. Use the tools provided to find "
        "live financial data and calculate metrics if needed. Always return a "
        "concise 3-sentence summary of the latest financial news for the requested company."
    )
    
    try:
        # The new standard uses a 'messages' list for execution state
        response = agent_executor.invoke({
            "messages": [
                ("system", system_prompt),
                ("user", f"Find the latest financial news for {company_name} and summarize it in exactly 3 sentences.")
            ]
        })
        
        print("\n--- Final Summary ---")
        # The final answer is the content of the last message in the sequence
        print(response["messages"][-1].content)
        
    except Exception as e:
        print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()