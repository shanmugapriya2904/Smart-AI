from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from step1_process import process_documents

# -----------------------------
# Load documents and models
# -----------------------------

chunks = process_documents()
texts = [chunk["text"] for chunk in chunks]

# Semantic model
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(texts)

dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

# Keyword model
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(texts)

# -----------------------------
# System Configuration
# -----------------------------

THRESHOLD = 0.85

ALLOWED_KEYWORDS = [
    "vpn", "printer", "outlook", "password",
    "network", "internet", "account",
    "email", "dns", "offline", "crash"
]


# -----------------------------
# Noise Detection Function
# -----------------------------

def is_noise(query):
    query = query.lower()
    return not any(keyword in query for keyword in ALLOWED_KEYWORDS)


# -----------------------------
# Hybrid Search Function
# -----------------------------

def hybrid_search(query, top_k=3):

    total_start = time.time()

    # 🔹 Embedding time
    embed_start = time.time()
    query_embedding = model.encode([query])
    embed_time = time.time() - embed_start

    # 🔹 Semantic search time
    search_start = time.time()
    distances, indices = index.search(np.array(query_embedding), top_k)
    search_time = time.time() - search_start

    # 🔹 Keyword search
    query_tfidf = vectorizer.transform([query])
    keyword_scores = (tfidf_matrix @ query_tfidf.T).toarray().flatten()

    results = []

    for i, idx in enumerate(indices[0]):

        semantic_score = float(distances[0][i])
        keyword_score = float(keyword_scores[idx])

        # Combine semantic + keyword score
        combined_score = (1 - semantic_score) * 0.7 + keyword_score * 0.3
        confidence = round(combined_score * 100, 2)

        # Strict threshold filtering
        if semantic_score > THRESHOLD:
            continue

        results.append({
            "rank": i + 1,
            "source": chunks[idx]["source"],
            "chunk_id": chunks[idx]["chunk_id"],
            "confidence": confidence,
            "text": chunks[idx]["text"]
        })

    total_time = time.time() - total_start

    return results, embed_time, search_time, total_time


# -----------------------------
# Main Program
# -----------------------------

if __name__ == "__main__":

    query = input("Enter your IT question: ")

    # 🔴 R5 Noise Detection
    if is_noise(query):
        print("\n🚫 This system handles only internal IT support questions.")
    else:
        results, embed_time, search_time, total_time = hybrid_search(query)

        if not results:
            print("\n❌ No reliable answer found. Please contact IT support.")
        else:
            print("\n🔎 Hybrid Search Results:\n")

            for r in results:
                print(f"Rank: {r['rank']}")
                print(f"Source: {r['source']}")
                print(f"Chunk ID: {r['chunk_id']}")
                print(f"Confidence: {r['confidence']}%")
                print("Answer Preview:", r["text"][:200])
                print("-" * 60)

        print("\n⏱ Performance Metrics:")
        print(f"Embedding Time: {round(embed_time, 4)} sec")
        print(f"Search Time: {round(search_time, 4)} sec")
        print(f"Total Response Time: {round(total_time, 4)} sec")