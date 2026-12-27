# ===== Import the libraries we need =====
# FastAPI: to build our web API
# CORS middleware: allows our future website (frontend) to talk to this API
# Our existing RAG functions from chat.py
# ===== Import the libraries we need =====
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq, RateLimitError

from search import DocumentSearch, question_language

# ===== Set up the same RAG system we built in chat.py =====
with open("api_key.txt", "r") as f:
    api_key = f.read().strip()

client = Groq(api_key=api_key)

print("Loading embedding model...")
embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

db_client = chromadb.PersistentClient(path="./chroma_db")
collection = db_client.get_collection("university_docs")
document_search = DocumentSearch(collection, embed_model)


def format_history(history, max_turns=3):
    # Long answers are cut short to stay inside Groq's token limit
    lines = []
    for turn in (history or [])[-max_turns:]:
        lines.append(f"Student: {turn.get('question', '')[:300]}")
        lines.append(f"Assistant: {turn.get('answer', '')[:400]}")
    return "\n".join(lines)


def translate_for_search(question, history=None):
    prompt = f"""Previous conversation (may be empty):
{format_history(history)}

The student just asked: "{question}"

Rewrite it as a single, clear, standalone English question suitable for searching documents. Use the previous conversation only to resolve references (like "iske liye", "uska", "that one"). If the question is already clear on its own, just translate it, or repeat it if it is in English. Only output the question, nothing else."""

    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",  # chhota model: sirf tarjuma, is ka Groq limit alag hai
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def retrieve_chunks(question, history=None):
    return document_search.search(translate_for_search(question, history))


def generate_answer(question, chunks, sources, history=None):
    context = ""
    for chunk, source in zip(chunks, sources):
        context += f"[From: {source}]\n{chunk}\n\n"

    prompt = f"""You are a helpful assistant answering questions about University of Azad Jammu & Kashmir (UAJK) policies, using ONLY the context below.

Rules:
- Only use information from the context provided. Do not use outside knowledge.
- If the answer is not in the context, say clearly that this information is not available in the provided documents.
- Format your answer as a bulleted list or numbered list whenever there are multiple points. Use short, clear points instead of long paragraphs.
- Do NOT mention any document names, file names, or sources anywhere in your answer.
- Some of the context is badly scanned text. If a number or table is unreadable or contradictory, do not guess or estimate it; say that this part is not clearly readable in the documents. Mention this only when it affects your answer; never add a general note about it.
- Keep the answer clear and concise.
- Use the previous conversation only to understand what the question refers to, never as a source of facts.
- Answer in the same language/style the question was asked in (English or Roman Urdu).

Previous conversation:
{format_history(history)}

Context:
{context}

Question: {question}

Write the whole answer in this language: {question_language(question)}

Answer:"""

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
    )
    return response.choices[0].message.content


# ===== Set up the FastAPI app itself =====
app = FastAPI()

# ===== Allow requests from any website (needed so our future frontend can call this) =====
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ===== Define what a "chat request" looks like =====
class ChatRequest(BaseModel):
    question: str
    history: Optional[List[Dict[str, str]]] = None


# ===== This is our main endpoint =====
@app.post("/chat")
def chat(request: ChatRequest):
    question = request.question

    try:
        chunks, sources = retrieve_chunks(question, request.history)
        answer = generate_answer(question, chunks, sources, request.history)
    except RateLimitError:
        raise HTTPException(429, "The free Groq limit has been reached. Please wait a minute and try again.")

    return {
        "answer": answer,
        "sources": list(dict.fromkeys(sources))
    }


# ===== A simple "health check" endpoint =====
@app.get("/")
def home():
    return {"message": "UAJK Chatbot API is running!"}