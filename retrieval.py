import chromadb
from sentence_transformers import SentenceTransformer
from config import VECTORDB_DIR, TOP_K_RESULTS

# ─────────────────────────────────────────
# Initialize (same client as ingestion)
# ─────────────────────────────────────────
chroma_client = chromadb.PersistentClient(path=VECTORDB_DIR)
collection = chroma_client.get_or_create_collection(
    name="research_papers",
    metadata={"hnsw:space": "cosine"}
)
embedder = SentenceTransformer('all-MiniLM-L6-v2')


def retrieve(query: str, top_k: int = TOP_K_RESULTS) -> list:
    """
    Core RAG retrieval function:
    1. Embed the user's question
    2. Search ChromaDB for most similar chunks
    3. Return top K results with metadata
    """
    if collection.count() == 0:
        return []

    # embed the question
    query_embedding = embedder.encode([query]).tolist()

    # search vector database
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, collection.count()),
        include=['documents', 'metadatas', 'distances']
    )

    # format results
    retrieved = []
    for i in range(len(results['ids'][0])):
        retrieved.append({
            "content": results['documents'][0][i],
            "paper_title": results['metadatas'][0][i]['paper_title'],
            "chunk_index": results['metadatas'][0][i]['chunk_index'],
            "relevance_score": round(1 - results['distances'][0][i], 3),
            "source": results['metadatas'][0][i]['source'],
        })

    return retrieved


def format_context(retrieved_chunks: list) -> str:
    """
    Format retrieved chunks into a context string
    to inject into Claude's prompt
    """
    if not retrieved_chunks:
        return "No relevant documents found."

    context = "RELEVANT EXCERPTS FROM YOUR RESEARCH PAPERS:\n"
    context += "=" * 50 + "\n\n"

    for i, chunk in enumerate(retrieved_chunks):
        context += f"[Source {i+1}] From: '{chunk['paper_title']}' "
        context += f"(Relevance: {chunk['relevance_score']})\n"
        context += f"{chunk['content']}\n\n"
        context += "-" * 30 + "\n\n"

    return context


if __name__ == "__main__":
    # test retrieval
    test_query = "What is machine learning?"
    print(f"Testing retrieval for: '{test_query}'")
    results = retrieve(test_query)
    print(format_context(results))

