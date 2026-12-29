import requests
import numpy as np
from pathlib import Path


OLLAMA = "http://localhost:11434"
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "qwen3:4b-instruct"
NEAREST_NEIGHBORS = 3


def chat(prompt: str):
    r = requests.post(f"{OLLAMA}/api/chat", json={
        "model": CHAT_MODEL,
        "stream": False,
        "messages": [{"role": "user", "content": prompt}]
    })
    return r.json()["message"]["content"]


def embed(text: list):
    r = requests.post(f"{OLLAMA}/api/embed", json={
        "model": EMBED_MODEL,
        "input": text
    })
    return np.array(r.json()["embeddings"])


def retrieve(query, chunks, chunk_vectors):
    k = NEAREST_NEIGHBORS
    q = embed([query])[0]
    chunk_scores = chunk_vectors @ q / (np.linalg.norm(chunk_vectors, axis=1) * np.linalg.norm(q))
    return [chunks[i] for i in np.argsort(chunk_scores)[::-1][:k]]


def main():
    chunks = []

    for file in Path("src/rag_bio").glob("*.md"):
        chunks.extend(line.strip() for line in file.read_text(encoding="utf-8").split("\n\n") if line.strip())

    chunk_vectors = embed(chunks)

    print(f"Indexed {len(chunks)} chunks\n")

    while True:
        query = input("Query: ")
        context = "\n\n".join(retrieve(query, chunks, chunk_vectors))
        prompt = f"""
        Instructions:
        Respond to the query using ONLY the context below. If the context doesn't contain the answer, say so.

        Context:
        {context}

        Query:
        {query}
        """

        print("\n" + chat(prompt) + "\n")


if __name__ == "__main__":
    main()