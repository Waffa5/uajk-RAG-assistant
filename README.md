# AskUAJK — Multilingual RAG Chatbot for Institutional Document Q&A

AskUAJK is a Retrieval-Augmented Generation (RAG) based chatbot developed as a 
Final Year Project at the University of Azad Jammu and Kashmir (UAJK). It enables 
students, faculty, and staff to ask natural language questions — in multiple 
languages — and get accurate answers sourced directly from official university 
documents.

## Features
- 📄 **Document Ingestion & OCR** — Automatically processes and extracts text from 
  scanned and digital institutional documents.
- ✂️ **Smart Chunking** — Splits documents into meaningful chunks for accurate retrieval.
- 🔍 **Vector Search with ChromaDB** — Embeds and stores document chunks for fast, 
  relevant semantic search.
- ⚡ **Groq LLM Integration** — Uses Groq's high-speed LLM inference for near-instant 
  response generation.
- 🌐 **Multilingual Support** — Understands and responds in multiple languages, 
  making it accessible to a diverse student body.
- 💻 **FastAPI Backend** — Robust, scalable API layer connecting the pipeline components.
- 🎨 **Custom Frontend** — Clean, responsive HTML/CSS/JS interface for chatting with 
  the assistant.

## Tech Stack
- **Backend:** Python, FastAPI
- **Vector Database:** ChromaDB
- **LLM:** Groq API
- **OCR/Document Processing:** [your OCR library, e.g. PyMuPDF/Tesseract]
- **Frontend:** HTML, CSS, JavaScript

## Use Case
Designed to help UAJK students and staff quickly find answers about admissions, 
academic policies, department information, and other institutional documents — 
without manually searching through PDFs and notices.

## Status
🚧 Final Year Project — currently in evaluation and testing phase.