# ===== Document search, shared by api.py, chat.py and build_database.py =====
# The embedding model reads only about 80 words at a time, so each chunk is
# searched through small "windows". A match returns the full chunk it came from.
# Keyword search (BM25) runs alongside it to catch exact names, numbers and terms.
import json
import math
import re
from collections import Counter

WINDOW_SIZE = 80
WINDOW_STEP = 60

# Cleanly typed documents. The scanned handbook is long and full of reading errors,
# so keyword search gives these extra weight.
CLEAN_DOCUMENTS = {"05_admission_policy.txt", "06_university_overview.txt"}
CLEAN_WEIGHT = 1.5

STOP_WORDS = set(
    "what is the are a an of for to in on do doe how i me my tell about say when where "
    "which who can and or it be with by from at thi that have ha uajk university".split()
)


def load_chunks():
    with open("chunks.json", "r", encoding="utf-8") as f:
        return json.load(f)


def title(chunk):
    # "05_admission_policy.txt" -> "admission policy"
    return chunk["source"][3:-4].replace("_", " ")


def make_windows(chunks):
    """Return (window text, chunk number) pairs."""
    windows = []
    for number, chunk in enumerate(chunks):
        words = chunk["text"].split()
        for start in range(0, max(1, len(words) - 20), WINDOW_STEP):
            text = " ".join(words[start:start + WINDOW_SIZE])
            windows.append((f"{title(chunk)}: {text}", number))
    return windows


def tokenize(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words]


class DocumentSearch:
    def __init__(self, collection, embed_model):
        self.collection = collection
        self.embed_model = embed_model
        self.chunks = load_chunks()
        self.counts = [Counter(tokenize(title(c) + " " + c["text"])) for c in self.chunks]
        self.lengths = [sum(c.values()) for c in self.counts]
        self.average = sum(self.lengths) / len(self.lengths)
        self.doc_freq = Counter(word for c in self.counts for word in c)

    def by_meaning(self, query, n):
        results = self.collection.query(
            query_embeddings=self.embed_model.encode([query]).tolist(), n_results=30
        )
        numbers = [meta["chunk"] for meta in results["metadatas"][0]]
        return list(dict.fromkeys(numbers))[:n]

    def by_keyword(self, query, n):
        scores = Counter()
        for word in set(tokenize(query)) - STOP_WORDS:
            df = self.doc_freq.get(word, 0)
            if not df:
                continue
            idf = math.log(1 + (len(self.chunks) - df + 0.5) / (df + 0.5))
            for i, count in enumerate(self.counts):
                tf = count[word]
                if tf:
                    scores[i] += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * self.lengths[i] / self.average))
        for i in scores:
            if self.chunks[i]["source"] in CLEAN_DOCUMENTS:
                scores[i] *= CLEAN_WEIGHT
        return [i for i, _ in scores.most_common(n)]

    def search(self, query):
        """Return the full text and source of the most useful chunks."""
        meaning = self.by_meaning(query, 2)
        found = meaning + self.by_keyword(query, 2)
        # Lists often run over a chunk's edge, so add the neighbours of the best match
        best = meaning[0]
        for i in (best + 1, best - 1):
            if 0 <= i < len(self.chunks) and self.chunks[i]["source"] == self.chunks[best]["source"]:
                found.append(i)
        found = list(dict.fromkeys(found))
        return [self.chunks[i]["text"] for i in found], [self.chunks[i]["source"] for i in found]


ROMAN_URDU_WORDS = set(
    "hai hain ka ke ki ko kya kia kaise kese kahan kab kaun kitni kitna kitne mein nahi nahin "
    "aur liye chahiye karna karni karein batao batayein sakta sakti sakte hota hoti hogi hoga "
    "mujhe mujy yeh wali wala".split()
)


def question_language(question):
    """Name the language the answer must be written in."""
    if re.search(r"[\u0600-\u06ff]", question):
        return "Urdu (Urdu script)"
    if ROMAN_URDU_WORDS & set(re.findall(r"[a-z]+", question.lower())):
        return "Roman Urdu (everyday Pakistani Urdu in English letters, not Hindi; keep common English terms such as admission and entry test)"
    return "English"
