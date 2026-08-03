# ===== Import the libraries we need =====
# FastAPI: to build our web API
# CORS middleware: allows our future website (frontend) to talk to this API
# Our existing RAG functions from chat.py
# ===== Import the libraries we need =====
from fastapi import FastAPI
from typing import List, Dict, Optional
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq

# ===== Set up the same RAG system we built in chat.py =====
with open("api_key.txt", "r") as f:
    api_key = f.read().strip()
client = Groq(api_key=api_key)

print("Loading embedding model...")
embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

db_client = chromadb.PersistentClient(path="./chroma_db")
collection = db_client.get_collection("university_docs")


def format_history(history, max_turns=3):
    if not history:
        return ""
    recent = history[-max_turns:]
    lines = []
    for turn in recent:
        lines.append(f"Student: {turn.get('question', '')}")
        lines.append(f"Assistant: {turn.get('answer', '')}")
    return "\n".join(lines)


def translate_for_search(question, history=None):
    history_text = format_history(history)

    prompt = f"""Previous conversation (may be empty):
{history_text}

The student just asked this follow-up question: "{question}"

Rewrite it as a single, clear, standalone English question suitable for searching documents. Use the previous conversation only to resolve pronouns or references (like "iske liye", "uska", "that one"). If the question is already clear and standalone, just translate/repeat it as-is. Only output the rewritten question, nothing else."""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def retrieve_chunks(question, history=None, n_results=3):
    search_query = translate_for_search(question, history)
    question_embedding = embed_model.encode([search_query])
    results = collection.query(
        query_embeddings=question_embedding.tolist(),
        n_results=n_results
    )
    chunks = results["documents"][0]
    sources = [meta["source"] for meta in results["metadatas"][0]]
    return chunks, sources


def generate_answer(question, chunks, sources, history=None):
    context = ""
    for chunk, source in zip(chunks, sources):
        context += f"[From: {source}]\n{chunk}\n\n"

    history_text = format_history(history)

    prompt = f"""You are a helpful assistant answering questions about University of Azad Jammu & Kashmir (UAJK) policies, using ONLY the context below.

Rules:
- Only use information from the context provided. Do not use outside knowledge.
- If the answer is not in the context, say clearly that this information is not available in the provided documents.
- Format your answer as a bulleted list or numbered list whenever there are multiple points. Use short, clear points instead of long paragraphs.
- Do NOT mention any document names, file names, or sources anywhere in your answer.
- Keep the answer clear and concise.
- Answer in the same language/style the question was asked in (English or Roman Urdu).
- Use the previous conversation below only to understand follow-up context (like what "it" or "that" refers to), never as a source of facts.

Previous conversation:
{history_text}

Context:
{context}

Question: {question}

Answer:"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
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
    history: Optional[List[Dict[str, str]]] = []


# ===== This is our main endpoint =====
@app.post("/chat")
def chat(request: ChatRequest):
    question = request.question
    history = request.history or []

    chunks, sources = retrieve_chunks(question, history)
    answer = generate_answer(question, chunks, sources, history)

    return {
        "answer": answer,
        "sources": list(set(sources))
    }

# ===== A simple "health check" endpoint =====
@app.get("/")
def home():
    return {"message": "UAJK Chatbot API is running!"}