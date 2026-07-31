import os
import json

input_folder = "extracted_text"
output_file = "chunks.json"

CHUNK_SIZE = 250
OVERLAP = 40


def split_into_chunks(text, source_name):
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + CHUNK_SIZE
        chunk_words = words[start:end]
        chunk_text = " ".join(chunk_words)
        chunks.append({"source": source_name, "text": chunk_text})
        start += CHUNK_SIZE - OVERLAP
    return chunks


all_chunks = []

for filename in os.listdir(input_folder):
    if filename.endswith(".txt"):
        file_path = os.path.join(input_folder, filename)
        with open(file_path, "r", encoding="utf-8") as f:
            text = f.read()
        print(f"Chunking: {filename}")
        document_chunks = split_into_chunks(text, filename)
        all_chunks.extend(document_chunks)
        print(f"   Created {len(document_chunks)} chunks")

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(all_chunks, f, ensure_ascii=False, indent=2)

print(f"\nDone! Total chunks created: {len(all_chunks)}")
print(f"Saved to: {output_file}")