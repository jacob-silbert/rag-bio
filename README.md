# rag-bio

A command-line chatbot that answers questions using a local RAG index of the developer's bio.

## Prerequisites

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally
- The models used by the chatbot:

```bash
ollama pull nomic-embed-text
ollama pull qwen3:4b-instruct
```

## Installation

From the repository root, install the project dependencies:

```bash
uv sync
```

## Usage

In the terminal, navigate to the project directory, then:

```bash
uv run python -m rag_bio.main
```

The chatbot indexes the Markdown files in `src/rag_bio`, retrieves the relevant chunks for each question, and then sends those chunks to the local chat model.

Enter a question at the `Query:` prompt. To stop the chatbot, press `Ctrl+C`.

## Improvements

- Add a vector DB
- Experiment with different chunking schemes
- Add evals to track performance changes
