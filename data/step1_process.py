from loader import load_documents
from chunker import chunk_text

def process_documents():
    docs = load_documents()

    all_chunks = []

    for doc in docs:
        chunks = chunk_text(doc["content"])

        for i, chunk in enumerate(chunks):
            all_chunks.append({
                "source": doc["filename"],
                "chunk_id": i,
                "text": chunk
            })

    return all_chunks


if __name__ == "__main__":
    chunks = process_documents()

    print("Total Chunks Created:", len(chunks))

    for c in chunks[:3]:
        print("\nSource:", c["source"])
        print("Chunk ID:", c["chunk_id"])
        print("Preview:", c["text"][:200])