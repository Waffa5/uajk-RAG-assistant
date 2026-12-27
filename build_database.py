from sentence_transformers import SentenceTransformer
import chromadb

from search import load_chunks, make_windows

print("Loading chunks.json...")
chunks = load_chunks()
windows = make_windows(chunks)

print(f"Loaded {len(chunks)} chunks.")

print("Loading embedding model (this may take a minute the first time)...")
model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

texts = [text for text, _ in windows]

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
    metadatas=[{"source": chunks[n]["source"], "chunk": n} for _, n in windows],
    ids=[f"window_{i}" for i in range(len(windows))]
)

print(f"\nDone! {len(chunks)} chunks ({len(windows)} search windows) have been embedded and saved to the database.")
print("The database is saved in the 'chroma_db' folder.")