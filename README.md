# FAQ Chatbot – E-commerce (Assignment 02)

BrownBox-style e-commerce FAQ chatbot using the [rjac/e-commerce-customer-support-qa](https://huggingface.co/datasets/rjac/e-commerce-customer-support-qa) dataset and LangChain with OpenAI.

## Run

1. **Get your OpenAI API key** (you need a paid or free OpenAI account):
   - Go to [https://platform.openai.com/api-keys](https://platform.openai.com/api-keys)
   - Sign in, then click **Create new secret key**
   - Copy the key (you won’t see it again). **Never share it or commit it to git.**

2. **Store the key in `.env`** (kept local, not committed):
   ```bash
   cd assignment_02
   cp .env.example .env
   ```
   Edit `.env` and replace `your-openai-api-key-here` with your real key.

3. **Install dependencies and run:**
   ```bash
   pip install -r requirements.txt
   python faq_chatbot.py
   ```
   The script loads `OPENAI_API_KEY` from `.env` automatically.
