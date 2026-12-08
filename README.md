# End-to-End RAG Pipeline

A lightweight Retrieval-Augmented Generation (RAG) example that extracts text from a PDF, splits it into overlapping chunks, creates sentence embeddings, and retrieves the chunks most relevant to a user query.

## Features

- PDF text extraction
- Configurable chunk size and overlap
- Local embeddings with `all-MiniLM-L6-v2`
- Cosine-similarity retrieval
- Command-line interface

## Requirements

- Python 3.10 or later
- Internet access on first run to download the embedding model

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS/Linux, activate the environment with:

```bash
source .venv/bin/activate
```

## Usage

Place the PDF in the project directory, then run:

```bash
python main.py RAG.pdf
```

Enter a query when prompted, or pass it directly:

```bash
python main.py RAG.pdf --query "What problem statements are included?" --top-k 5
```

Useful options:

```text
-k, --top-k       Number of matching chunks to display (default: 3)
--chunk-size      Number of words in each chunk (default: 500)
--overlap         Number of overlapping words (default: 50)
```

## How It Works

1. Extract text from the PDF.
2. Split it into overlapping word-based chunks.
3. Encode the chunks and query with `all-MiniLM-L6-v2`.
4. Rank chunks using cosine similarity.
5. Print the highest-scoring chunks.

## Project Files

- `main.py` – executable RAG pipeline
- `requirements.txt` – Python dependencies
- `.gitignore` – files excluded from Git
- `Untitled5 (1).ipynb` – original Colab notebook
