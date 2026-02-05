# E-commerce FAQ Chatbot

A BrownBox-style e-commerce FAQ chatbot that answers questions using the [rjac/e-commerce-customer-support-qa](https://huggingface.co/datasets/rjac/e-commerce-customer-support-qa) dataset and **LangChain** with **OpenAI** (gpt-4o-mini).

**What it does:**

- Loads the dataset from Hugging Face.
- Extracts and deduplicates Q&A pairs from the `qa` column.
- Builds a context from the first 500 pairs.
- Answers user questions via OpenAI (gpt-4o-mini).
- Matches by **topic and meaning** (e.g. returns, shipping, account) so paraphrased questions get answered from the FAQ.
- Replies are FAQ-only; unknown topics get “I don’t have that information in our FAQ.”

---

## Prerequisites

- **Python 3.9+**
- **OpenAI API key** with access to Chat Completions (create at [platform.openai.com/api-keys](https://platform.openai.com/api-keys)).

---

## Setup and run

1. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

2. **Configure the API key** (not committed to git):

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and set `OPENAI_API_KEY=your-openai-api-key-here`.

3. **Run the chatbot:**

   ```bash
   python faq_chatbot.py
   ```

   The script loads `OPENAI_API_KEY` from `.env` in the same directory. Ask questions about orders, returns, shipping, account, warranty, etc. Type `quit`, `exit`, or `q` to stop.

### Example terminal output:

![Chatbot terminal output](Desktop-screenshot-02-05-2026_03_01_PM.png)

---

## Dependencies (requirements.txt)

- `python-dotenv` – load `OPENAI_API_KEY` from `.env`
- `datasets` – load the Hugging Face dataset
- `langchain`, `langchain-core`, `langchain-openai` – prompts, chain, OpenAI chat
- `openai` – OpenAI API client
