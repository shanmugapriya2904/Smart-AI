from sentence_transformers import SentenceTransformer
import numpy as np
from embedder import create_vector_store

# Load model + index once
model = SentenceTransformer("all-MiniLM-L6-v2")
index, chunks = create_vector_store()

THRESHOLD = 0.85


def search_query(query, top_k=3):
    query_embedding = model.encode([query])
    distances, indices = index.search(np.array(query_embedding), top_k)

    best_score = float(distances[0][0])

    # Strict threshold
    if best_score > THRESHOLD:
        return None

    results = []

    for rank, idx in enumerate(indices[0]):
        score = float(distances[0][rank])

        confidence = round((1 - score) * 100, 2)

        results.append({
            "rank": rank + 1,
            "source": chunks[idx]["source"],
            "chunk_id": chunks[idx]["chunk_id"],
            "score": score,
            "confidence": confidence,
            "text": chunks[idx]["text"]
        })

    return results


if __name__ == "__main__":
    query = input("Enter your IT question: ")

    results = search_query(query)

    if results is None:
        print("\n❌ No reliable answer found. Please contact IT support.")
    else:
        print("\n🔎 Top Matching Results:\n")

        for r in results:
            print(f"Rank: {r['rank']}")
            print(f"Source: {r['source']}")
            print(f"Chunk ID: {r['chunk_id']}")
            print(f"Confidence: {r['confidence']}%")
            print("Answer Preview:", r["text"][:200])
            print("-" * 60)