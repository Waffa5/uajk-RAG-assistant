import json
from sentence_transformers import SentenceTransformer
import chromadb

print("Loading chunks.json...")
with open("chunks.json", "r", encoding="utf-8") as f:
    chunks = json.load(f)

print(f"Loaded {len(chunks)} chunks.")

print("Loading embedding model (this may take a minute the first time)...")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

texts = [chunk["text"] for chunk in chunks]

print("Creating embeddings for all chunks (this may take a few minutes)...")
embeddings = model.encode(texts, show_progress_bar=True)

client = chromadb.PersistentClient(path="./chroma_db")

try:
    client.delete_collection("university_docs")
except Exception:
    pass

collection = client.create_collection("university_docs")

print("Saving chunks into the vector database...")

collection.add(
    embeddings=embeddings.tolist(),
    documents=texts,
    metadatas=[{"source": chunk["source"]} for chunk in chunks],
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

print(f"\nDone! {len(chunks)} chunks have been embedded and saved to the database.")
print("The database is saved in the 'chroma_db' folder.")