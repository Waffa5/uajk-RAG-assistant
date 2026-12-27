# AskUAJK: multilingual RAG chatbot for institutional document Q&A

AskUAJK is a chatbot developed as a Final Year Project at the University of Azad Jammu and Kashmir (UAJK). Students, faculty and staff can ask questions in English or Roman Urdu and get answers drawn from university policy documents. If the answer is not in the documents, it says so.

## Features

- Answers in the language of the question
- Understands follow-up questions, such as "Aur LLB ke liye?"
- Searches by meaning and by keyword
- Shows which documents were searched
- Keeps the chat in the browser until "New chat" is pressed
- Reads scanned documents with Tesseract OCR (English and Urdu)

## How it works

1. **Understand:** the question is translated to clear English with a small AI model.
2. **Search:** 7 policy documents are searched in two ways: by meaning (Sentence Transformers and ChromaDB) and by keyword (BM25).
3. **Select:** only the most relevant sections are kept.
4. **Answer:** a larger AI model writes a short answer from those sections.

This approach is called retrieval-augmented generation (RAG).

## Built with

- Python and FastAPI
- ChromaDB and Sentence Transformers
- Groq API (GPT-OSS 20B and 120B)
- pdfplumber and Tesseract for reading documents
- HTML, CSS and JavaScript

## Setup

You need Python 3.13 and a free [Groq API key](https://console.groq.com/keys).

1. Install the packages:

   ```
   pip install -r requirements.txt
   ```

2. Create a file named `api_key.txt` in this folder and paste your Groq key into it. Git ignores this file. Never share it.

3. Build the search database. This is needed once, and again whenever the documents change:

   ```
   python build_database.py
   ```

4. On Windows, double-click `start_chatbot.bat`. On other systems, run the server and then open `index.html`:

   ```
   python -m uvicorn api:app --port 8001
   ```

## Files

| File | Purpose |
|---|---|
| `index.html` | The chat page |
| `api.py` | The web server behind the page |
| `search.py` | Finds the right document sections |
| `chat.py` | A terminal version of the chatbot |
| `extract_text.py` | Step 1 of adding documents: reads text from the files |
| `chunk_text.py` | Step 2: splits the text into sections |
| `build_database.py` | Step 3: builds the search database |

## Known limits

- The grading policy and parts of the student handbook come from poor scans, so some answers, grading above all, can be incomplete or wrong.
- AI answers can contain mistakes. Confirm important details with the university.
- The free Groq plan allows only a few questions per minute.
