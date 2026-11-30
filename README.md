# Prompt Automation Challenge — Gemini & LangChain

Modular, schema-enforced prompt automation pipelines built using **LangChain (`langchain-google-genai`)** and **Google Gemini** for evaluating AI and Quantum automation across low, medium, and high criticality domains.

## Architecture & Evaluation Highlights
- **Coding Style:** Clean modular design (`llm_client.py`, `main.py`, `task1.py`, `task2.py`, `task3.py`, and unit tests in `test_tasks.py`), PEP 8 compliance, type annotations, and docstrings.
- **Error Handling:** Explicit handling for missing environment variables (`EnvironmentError`), Pydantic schema validation failures (`ValidationError`), LangChain parser exceptions (`OutputParserException`), automatic retries, and model fallback chains (`.with_fallbacks()`).
- **LangChain API Usage:** Uses `ChatPromptTemplate`, LCEL chains (`prompt | structured_llm`), `RunnableConfig` metadata, and native JSON-schema structured outputs (`with_structured_output`).
- **Secure Coding:** API credentials are loaded strictly via `os.getenv("GOOGLE_API_KEY")` / `os.getenv("GEMINI_API_KEY")` and wrapped in `pydantic.SecretStr` with `.env` excluded via `.gitignore`.

## Setup & Execution
```bash
pip install -r requirements.txt
export GOOGLE_API_KEY="your_api_key_here"
python main.py