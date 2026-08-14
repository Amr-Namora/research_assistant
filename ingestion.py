import os
import PyPDF2
import chromadb
from sentence_transformers import SentenceTransformer
from config import PAPERS_DIR, VECTORDB_DIR, CHUNK_SIZE, CHUNK_OVERLAP

# ─────────────────────────────────────────
# Initialize ChromaDB and embedding model
# ─────────────────────────────────────────
chroma_client = chromadb.PersistentClient(path=VECTORDB_DIR)
collection = chroma_client.get_or_create_collection(
    name="research_papers",
    metadata={"hnsw:space": "cosine"}
)

# embedding model — runs locally, no API needed
embedder = SentenceTransformer('all-MiniLM-L6-v2')


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract all text from a PDF file"""
    text = ""
    with open(pdf_path, 'rb') as f:
        reader = PyPDF2.PdfReader(f)
        for page_num, page in enumerate(reader.pages):
            page_text = page.extract_text()
            if page_text:
                text += f"\n[Page {page_num + 1}]\n{page_text}"
    return text


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    """
    Split text into overlapping chunks.
    Overlap ensures we don't lose context at chunk boundaries.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():  # skip empty chunks
            chunks.append(chunk)
        start = end - overlap  # overlap with previous chunk
    return chunks


def ingest_paper(pdf_path: str, paper_title: str = None):
    """
    Full ingestion pipeline:
    1. Extract text from PDF
    2. Split into chunks
    3. Embed each chunk
    4. Store in ChromaDB
    """
    if not paper_title:
        paper_title = os.path.basename(pdf_path).replace('.pdf', '')

    print(f"📄 Ingesting: {paper_title}")

    # step 1: extract text
    text = extract_text_from_pdf(pdf_path)
    if not text.strip():
        print(f"⚠️  No text found in {paper_title}")
        return False

    print(f"   ✓ Extracted {len(text)} characters")

    # step 2: chunk
    chunks = chunk_text(text)
    print(f"   ✓ Split into {len(chunks)} chunks")

    # step 3: embed
    embeddings = embedder.encode(chunks).tolist()
    print(f"   ✓ Generated {len(embeddings)} embeddings")

    # step 4: store in ChromaDB
    # check if paper already exists and remove old version
    existing = collection.get(where={"paper_title": paper_title})
    if existing['ids']:
        collection.delete(where={"paper_title": paper_title})
        print(f"   ✓ Removed old version of {paper_title}")

    # store chunks with metadata
    collection.add(
        documents=chunks,
        embeddings=embeddings,
        ids=[f"{paper_title}_chunk_{i}" for i in range(len(chunks))],
        metadatas=[{
            "paper_title": paper_title,
            "chunk_index": i,
            "source": pdf_path,
            "total_chunks": len(chunks)
        } for i in range(len(chunks))]
    )

    print(f"   ✅ Successfully ingested {paper_title}!")
    return True


def ingest_all_papers():
    """Ingest all PDFs in the papers folder"""
    pdf_files = [f for f in os.listdir(PAPERS_DIR) if f.endswith('.pdf')]

    if not pdf_files:
        print("No PDF files found in papers/ folder")
        return

    print(f"Found {len(pdf_files)} PDF files to ingest\n")

    success = 0
    for pdf_file in pdf_files:
        pdf_path = os.path.join(PAPERS_DIR, pdf_file)
        if ingest_paper(pdf_path):
            success += 1

    print(f"\n✅ Ingested {success}/{len(pdf_files)} papers successfully")
    print(f"Total chunks in database: {collection.count()}")


def list_ingested_papers():
    """Show all papers currently in the vector database"""
    results = collection.get()
    if not results['ids']:
        print("No papers ingested yet.")
        return

    papers = set()
    for metadata in results['metadatas']:
        papers.add(metadata['paper_title'])

    print(f"\n📚 Ingested papers ({len(papers)}):")
    for paper in sorted(papers):
        chunks = sum(1 for m in results['metadatas'] if m['paper_title'] == paper)
        print(f"   - {paper} ({chunks} chunks)")


if __name__ == "__main__":
    ingest_all_papers()
    list_ingested_papers()
