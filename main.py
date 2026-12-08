import argparse
import sys
from pathlib import Path

import numpy as np
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"


def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract text from every page of a PDF."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_parts.append(page_text)
    return "\n".join(text_parts)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping word-based chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be at least 0 and less than chunk_size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), step)]


def cosine_similarity(query_embedding: np.ndarray, chunk_embeddings: np.ndarray) -> np.ndarray:
    """Calculate cosine similarity between one query and multiple chunks."""
    query_vector = np.asarray(query_embedding).reshape(1, -1)
    chunk_vectors = np.asarray(chunk_embeddings)

    query_norm = np.linalg.norm(query_vector, axis=1, keepdims=True)
    chunk_norm = np.linalg.norm(chunk_vectors, axis=1, keepdims=True)
    denominator = np.maximum(query_norm * chunk_norm, 1e-12)
    return (query_vector @ chunk_vectors.T / denominator.T).flatten()


def retrieve_chunks(
    query: str,
    chunks: list[str],
    chunk_embeddings: np.ndarray,
    model: SentenceTransformer,
    top_k: int = 3,
) -> list[dict]:
    """Retrieve the chunks most similar to a query."""
    if not chunks:
        return []

    query_embedding = model.encode([query], convert_to_numpy=True)
    similarities = cosine_similarity(query_embedding, chunk_embeddings)
    top_indices = np.argsort(similarities)[::-1][:top_k]

    return [
        {"chunk": chunks[int(idx)], "score": float(similarities[int(idx)])}
        for idx in top_indices
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retrieve relevant chunks from a PDF using RAG.")
    parser.add_argument("pdf", nargs="?", default="RAG.pdf",
                        help="Path to the source PDF")
    parser.add_argument("-q", "--query", help="Question or search text")
    parser.add_argument("-k", "--top-k", type=int, default=3, help="Number of results")
    parser.add_argument("--chunk-size", type=int, default=500, help="Words per chunk")
    parser.add_argument("--overlap", type=int, default=50, help="Overlapping words")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    pdf_path = Path(args.pdf)

    try:
        text = extract_text_from_pdf(pdf_path)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.top_k <= 0:
        print("Error: top-k must be greater than zero.", file=sys.stderr)
        return 1

    chunks = chunk_text(text, args.chunk_size, args.overlap)
    if not chunks:
        print("Error: The PDF contains no readable text.", file=sys.stderr)
        return 1

    query = args.query or input("Enter your query: ").strip()
    if not query:
        print("Error: Query cannot be empty.", file=sys.stderr)
        return 1

    print("Loading embedding model...")
    model = SentenceTransformer(MODEL_NAME)
    chunk_embeddings = model.encode(chunks, convert_to_numpy=True, show_progress_bar=True)
    retrieved = retrieve_chunks(query, chunks, chunk_embeddings, model, args.top_k)

    for i, result in enumerate(retrieved, start=1):
        print(f"Rank {i} (Score: {result['score']:.4f}):\n{result['chunk']}\n{'-' * 50}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
