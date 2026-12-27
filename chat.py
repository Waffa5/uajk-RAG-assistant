from sentence_transformers import SentenceTransformer
import chromadb
from groq import Groq

from search import DocumentSearch, question_language

with open("api_key.txt", "r") as f:
    api_key = f.read().strip()

client = Groq(api_key=api_key)

print("Loading embedding model...")
embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

db_client = chromadb.PersistentClient(path="./chroma_db")
collection = db_client.get_collection("university_docs")
document_search = DocumentSearch(collection, embed_model)


def translate_for_search(question):
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",  # chhota model: sirf tarjuma, is ka Groq limit alag hai
        messages=[
            {"role": "user", "content": f"Translate the following question to clear English. If it is already in English, just repeat it as-is. Only output the translated question, nothing else.\n\nQuestion: {question}"}
        ],
        temperature=0,
    )
    return response.choices[0].message.content.strip()


def retrieve_chunks(question):
    return document_search.search(translate_for_search(question))


def generate_answer(question, chunks, sources):
    context = ""
    for chunk, source in zip(chunks, sources):
        context += f"[From: {source}]\n{chunk}\n\n"

    prompt = f"""You are a helpful assistant answering questions about University of Azad Jammu & Kashmir (UAJK) policies, using ONLY the context below.

Rules:
- Only use information from the context provided. Do not use outside knowledge.
- If the answer is not in the context, say clearly that this information is not available in the provided documents.
- Format your answer as a bulleted list or numbered list whenever there are multiple points. Use short, clear points instead of long paragraphs.
- Do NOT mention the document/file name after every single point. Only add ONE line at the very end of your full answer, formatted exactly like this: "Source: [document names]"
- Some of the context is badly scanned text. If a number or table is unreadable or contradictory, do not guess or estimate it; say that this part is not clearly readable in the documents. Mention this only when it affects your answer; never add a general note about it.
- Keep the answer clear and concise.
- Answer in the same language/style the question was asked in (English or Roman Urdu).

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


print("\nUAJK Chatbot is ready! Type your question, or type 'exit' to quit.\n")

while True:
    question = input("You: ")
    if question.lower() == "exit":
        print("Goodbye!")
        break
    chunks, sources = retrieve_chunks(question)
    answer = generate_answer(question, chunks, sources)
    print(f"\nBot: {answer}\n")