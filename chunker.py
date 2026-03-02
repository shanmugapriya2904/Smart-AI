def chunk_text(text, chunk_size=250, overlap=50):
    """
    Splits text into chunks of approx 700 characters
    with 100 character overlap.
    """

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]

        chunks.append(chunk)

        start = end - overlap

    return chunks
    