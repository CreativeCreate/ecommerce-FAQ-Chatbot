# ---------------------------------------------------------------------------
# FAQ Chatbot for E-commerce Customer Support
# Uses the rjac/e-commerce-customer-support-qa dataset and LangChain + OpenAI.
# API key: must be set in .env as OPENAI_API_KEY
# ---------------------------------------------------------------------------
import json
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(Path(__file__).resolve().parent / ".env")

from datasets import load_dataset
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


# ---------------------------------------------------------------------------
# Step 1: Load the e-commerce customer support QA dataset from Hugging Face.
# ---------------------------------------------------------------------------
def load_faq_dataset():
    print("Loading dataset from Hugging Face...")
    dataset = load_dataset("rjac/e-commerce-customer-support-qa", split="train")
    return dataset


# ---------------------------------------------------------------------------
# Step 2: Extract Q&A pairs from the 'qa' column (JSON)
# Parse each row's 'qa' column (JSON string) and collect all question-answer pairs.
# Returns a list of (question, answer) tuples. We deduplicate by question text.
# ---------------------------------------------------------------------------
def extract_qa_pairs(dataset):
    qa_pairs = []                   # List of (question, answer) tuples
    seen_questions = set()     # Set of question texts to avoid duplicates

    for row in dataset:
        qa_str = row.get("qa")
        if not qa_str:
            continue
        try:
            qa_data = json.loads(qa_str)
            # Get the knowledge items from the JSON data
            knowledge = qa_data.get("knowledge", [])
            # Iterate through the knowledge items
            for item in knowledge:
                # Extract the question and answer from the knowledge item
                q = item.get("customer_summary_question", "").strip()
                a = item.get("agent_summary_solution", "").strip()
                # Add question-answer pair if it's valid and not already seen
                if q and a and q not in seen_questions:
                    seen_questions.add(q)
                    qa_pairs.append((q, a))
        # If there is an error, continue to the next row
        except (json.JSONDecodeError, KeyError):
            continue

    return qa_pairs


# ---------------------------------------------------------------------------
# Step 3: Build one big FAQ text to use as context for the LLM
# Turn a list of (question, answer) pairs into a single string.
# Optional: limit number of pairs to stay within model context limits.
# ---------------------------------------------------------------------------
def build_faq_context(qa_pairs, max_pairs=None):
    if max_pairs is not None:
        qa_pairs = qa_pairs[:max_pairs]
    lines = []
    # Iterate through the question-answer pairs and add them to the lines list
    for i, (q, a) in enumerate(qa_pairs, 1):
        lines.append(f"Q{i}: {q}\nA{i}: {a}")
    # Join the lines with two newlines between each pair
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Step 4: Create the LangChain prompt and chain
# Build a LangChain chain: prompt + LLM + output parser.
# Uses OpenAI (requires OPENAI_API_KEY to be set in .env).
# ---------------------------------------------------------------------------
def create_chat_chain():
    # Build the system instruction for the chatbot
    system_instruction = """You are a helpful FAQ chatbot for BrownBox, an e-commerce retailer.
Answer the user's question using ONLY the following FAQ. Be concise and friendly.

Important: Match by topic and meaning, not exact words. If the user asks about something clearly covered in the FAQ (e.g. returns, return policy, refunds, shipping, delivery, account, login, orders, warranty, cancellation), answer using the relevant FAQ content even if their phrasing is different (e.g. "what's your return policy?", "how do returns work?", "do you accept returns?" are all about returns).

Only say "I don't have that information in our FAQ. Please contact customer support." when the topic is truly not covered in the FAQ. Do not make up details."""
    # Build the prompt for the chatbot
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_instruction + "\n\n--- FAQ ---\n{faq_context}\n--- End FAQ ---"),
        ("human", "{user_question}"),
    ])
    # Build the LLM for the chatbot 
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    # Build the chain for the chatbot
    chain = prompt | llm | StrOutputParser()
    return chain


# ---------------------------------------------------------------------------
# Main function to run the chatbot
# Load dataset and build FAQ context once at startup.
# Then answer in a loop until user quits.
# ---------------------------------------------------------------------------
def main():
    # Load dataset and build FAQ context once at startup
    dataset = load_faq_dataset()
    qa_pairs = extract_qa_pairs(dataset)
    print(f"Extracted {len(qa_pairs)} unique Q&A pairs.")

    # Build the FAQ context
    # cap pairs to avoid exceeding context window
    max_pairs = 500
    faq_context = build_faq_context(qa_pairs, max_pairs=max_pairs)
    print(f"Using first {min(len(qa_pairs), max_pairs)} pairs as FAQ context.\n")

    # Build the chain for the chatbot
    chain = create_chat_chain()
    
    # Print the welcome message
    print("=" * 60)
    print("BrownBox E-commerce FAQ Chatbot")
    print("Ask a question about orders, returns, account, delivery, etc.")
    print("Type 'quit' or 'exit' to stop.")
    print("=" * 60)

    # Loop until the user quits
    while True:
        # Get the user input    
        try:
            user_input = input("\nYou: ").strip()
        # If the user input is EOF or KeyboardInterrupt, print the goodbye message and break the loop
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        # If the user input is empty, continue to the next iteration
        if not user_input:
            continue
        # If the user input is "quit", "exit", or "q", print the goodbye message and break the loop
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        # Get the response from the chatbot
        response = chain.invoke({
            "faq_context": faq_context,
            "user_question": user_input,
        })
        # Print the response from the chatbot
        print(f"\nBot: {response}")


if __name__ == "__main__":
    main()
