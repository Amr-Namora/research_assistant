import os
import json
import requests
from datetime import datetime
from retrieval import retrieve, format_context
from ingestion import ingest_all_papers, list_ingested_papers, collection
from config import MEMORY_DIR, TOP_K_RESULTS

# ─────────────────────────────────────────
# OLLAMA SETTINGS
# ─────────────────────────────────────────
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "gemma4:31b-cloud"


# ─────────────────────────────────────────
# PERSISTENT MEMORY
# ─────────────────────────────────────────
MEMORY_FILE = os.path.join(MEMORY_DIR, "research_memory.json")


def load_memory() -> dict:
    if os.path.exists(MEMORY_FILE):
        with open(MEMORY_FILE, 'r') as f:
            return json.load(f)
    return {
        "conversations": [],
        "papers_read": [],
        "last_session": None
    }


def save_memory(memory: dict):
    os.makedirs(MEMORY_DIR, exist_ok=True)
    memory["last_session"] = datetime.now().isoformat()
    with open(MEMORY_FILE, 'w') as f:
        json.dump(memory, f, indent=2)


def update_memory(memory: dict, question: str, answer: str, sources: list):
    memory["conversations"].append({
        "timestamp": datetime.now().isoformat(),
        "question": question,
        "answer_summary": answer[:200] + "..." if len(answer) > 200 else answer,
        "sources_used": [s["paper_title"] for s in sources]
    })
    for source in sources:
        if source["paper_title"] not in memory["papers_read"]:
            memory["papers_read"].append(source["paper_title"])
    memory["conversations"] = memory["conversations"][-20:]


# ─────────────────────────────────────────
# LLM CALL via OLLAMA
# ─────────────────────────────────────────
def call_llm(prompt: str) -> str:
    """Call Ollama API — free, runs locally"""
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False
            },
            timeout=120
        )
        if response.status_code == 200:
            return response.json().get("response", "").strip()
        return f"Error: HTTP {response.status_code} - {response.text}"
    except requests.exceptions.Timeout:
        return "Error: Request timed out. Please try again."
    except requests.exceptions.ConnectionError:
        return "Error: Cannot connect to Ollama. Make sure it is running."
    except Exception as e:
        return f"Error: {str(e)}"


# ─────────────────────────────────────────
# CORE RAG FUNCTION
# ─────────────────────────────────────────
def ask(question: str, memory: dict) -> str:
    """
    RAG Pipeline:
    1. RETRIEVAL  — search ChromaDB locally (free)
    2. AUGMENT    — build prompt with retrieved chunks
    3. GENERATION — call Ollama LLM (free)
    4. MEMORY     — save interaction to persistent memory
    """
    print(f"\n🔍 Searching knowledge base...")

    # ── STEP 1: RETRIEVAL ──
    chunks = retrieve(question, top_k=TOP_K_RESULTS)

    if not chunks:
        return "No relevant content found in your papers. Please ingest some PDFs first using the 'ingest' command."

    unique_papers = set(c['paper_title'] for c in chunks)
    print(f"   ✓ Found {len(chunks)} relevant chunks from {len(unique_papers)} paper(s)")

    # ── STEP 2: AUGMENTATION ──
    context = format_context(chunks)

    # include recent memory for context-aware responses
    memory_context = ""
    if memory["conversations"]:
        recent = memory["conversations"][-3:]
        memory_context = "RECENT CONVERSATION HISTORY:\n"
        for conv in recent:
            memory_context += f"Q: {conv['question']}\n"
            memory_context += f"A: {conv['answer_summary']}\n\n"

    augmented_prompt = f"""You are a Personal Research Assistant. 
Answer the question below using ONLY the provided excerpts from the user's research papers.

Rules:
- Always cite which paper each piece of information comes from
- If the answer is not in the provided excerpts, say so clearly
- Be precise and academic in your response
- Format your answer clearly with sections if needed

{memory_context}
{context}

USER QUESTION: {question}

Answer based on the excerpts above and cite your sources clearly:"""

    print(f"   ✓ Built augmented prompt ({len(augmented_prompt)} chars)")
    print(f"   🤖 Calling LLM via Ollama...")

    # ── STEP 3: GENERATION ──
    answer = call_llm(augmented_prompt)

    if answer.startswith("Error:"):
        return answer

    # ── STEP 4: PERSISTENT MEMORY ──
    update_memory(memory, question, answer, chunks)
    save_memory(memory)
    print(f"   ✓ Memory updated")

    return answer


# ─────────────────────────────────────────
# INTERACTIVE CLI
# ─────────────────────────────────────────
def main():
    print("=" * 60)
    print("📚 Personal Research Assistant (RAG)")
    print("   Powered by: ChromaDB + Ollama (100% free)")
    print("=" * 60)
    print("Commands:")
    print("  'ingest' — scan and ingest all PDFs in papers/ folder")
    print("  'list'   — show all available papers")
    print("  'memory' — show conversation history")
    print("  'quit'   — exit")
    print("  anything else — ask a research question")
    print("=" * 60)

    memory = load_memory()

    if memory["last_session"]:
        print(f"\nWelcome back! Last session: {memory['last_session']}")
        print(f"Papers explored: {len(memory['papers_read'])}")
        print(f"Previous questions: {len(memory['conversations'])}")

    print()

    while True:
        try:
            user_input = input("You: ").strip()

            if not user_input:
                continue

            elif user_input.lower() == 'quit':
                print("Goodbye! Your research history has been saved.")
                break

            elif user_input.lower() == 'ingest':
                ingest_all_papers()

            elif user_input.lower() == 'list':
                list_ingested_papers()

            elif user_input.lower() == 'memory':
                if memory["conversations"]:
                    print(f"\nConversation history ({len(memory['conversations'])} entries):")
                    for conv in memory["conversations"][-5:]:
                        print(f"  Q: {conv['question']}")
                        print(f"  Sources: {', '.join(conv['sources_used'])}\n")
                else:
                    print("No conversation history yet.")

            else:
                answer = ask(user_input, memory)
                print(f"\nAssistant: {answer}\n")

        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
