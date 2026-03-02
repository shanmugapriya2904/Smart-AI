from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from step1_process import process_documents


def create_vector_store():
    # Load embedding model
    model = SentenceTransformer("all-MiniLM-L6-v2")

    # Get chunks
    chunks = process_documents()

    # Extract text
    texts = [chunk["text"] for chunk in chunks]

    # Convert text to embeddings
    embeddings = model.encode(texts)

    # Create FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)

    # Add embeddings to index
    index.add(np.array(embeddings))

    return index, chunks


if __name__ == "__main__":
    index, chunks = create_vector_store()

    print("✅ Vector store created successfully!")
    print("Total vectors stored:", index.ntotal)