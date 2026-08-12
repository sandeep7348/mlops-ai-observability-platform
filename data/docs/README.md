
# RAG documents

Put your PDFs, TXT files, or Markdown files in this directory.

Then call:

POST /rag/ingest

The system chunks the documents, creates local embeddings, stores vectors in Qdrant, retrieves relevant chunks, and sends only retrieved context to the local Ollama model.
