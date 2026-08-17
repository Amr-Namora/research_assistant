📚 Personal Research Assistant (Local RAG)

A 100% local, privacy-preserving Retrieval-Augmented Generation (RAG) system.
This project allows you to ingest PDF research papers, search through them
semantically, and ask questions using a local Large Language Model (LLM).
Everything runs locally without the need for paid APIs.

📂 Project Structure (Folder Hierarchy)

research-assistant/
│
├── config.py             # Global configuration and path variables
├── ingestion.py          # PDF extraction, chunking, and vector database storage
├── retrieval.py          # Semantic search and context formatting logic
├── agent.py              # Main application execution and interactive CLI
│
├── papers/               # 📁 (Create this) Place your PDF research papers here
├── vectordb/             # 📁 (Auto-generated) ChromaDB local storage
└── memory/               # 📁 (Auto-generated) Saves conversation history (JSON)

🧩 Detailed Explanation of Components

  - config.py: The central configuration file. It dynamically sets up absolute
    paths for data storage (papers, vectordb, memory) and defines core RAG
    hyper-parameters like CHUNK_SIZE (500) and CHUNK_OVERLAP (50).
  - ingestion.py: The data processing pipeline. It reads PDFs from the papers/
    directory using PyPDF2, splits the text into overlapping chunks, generates
    dense vector embeddings using sentence-transformers, and saves them
    persistently in a local ChromaDB instance.
  - retrieval.py: The search engine of the system. It takes a user's question,
    converts it into an embedding, and queries ChromaDB using cosine similarity
    to find the top 5 most relevant text chunks. It then formats these excerpts
    into a context block.
  - agent.py: The main user interface and orchestrator. It manages a persistent
    chat history (research_memory.json), combines the retrieved document context
    with the user's question, and sends the augmented prompt to the local LLM
    via the Ollama API.

⚙️ Technologies, Tools, and Libraries Required

To run this project seamlessly, you need the following tools and Python
libraries:

External Tools:

  - Ollama: Required to run the Large Language Model locally.

Python Libraries (requirements.txt):

PyPDF2==3.0.1
chromadb==0.4.24
sentence-transformers==2.2.2
requests

🔗 Large Files and Pre-trained Models

This project relies on pre-trained AI models. To keep the repository
lightweight, these models are not included in the source code. They will be
downloaded automatically by their respective libraries on the first run.

1.  Embedding Model: all-MiniLM-L6-v2
      - Role: Converts text into vector numbers.
      - Source: Hugging Face - sentence-transformers/all-MiniLM-L6-v2
      - Note: Automatically downloaded by the sentence-transformers library
        during ingestion.
2.  Language Model (LLM): gemma4:31b-cloud (Configured in agent.py)
      - Role: Generates the final answers based on document context.
      - Source: Ollama Model Library
      - Note: Must be manually pulled via Ollama before running the app (see
        setup instructions below).

🚀 How to Run the Code

Follow these steps to set up and run the project without any issues:

Step 1: Install Dependencies

Ensure you have Python 3.8+ installed. Open your terminal and install the
required Python libraries:

pip install PyPDF2 chromadb sentence-transformers requests

Step 2: Install and Setup Ollama

1.  Download and install Ollama from ollama.com.
2.  Open a terminal and download the required model (as defined in agent.py).
    Ensure the Ollama server is running in the background.

ollama run gemma4:31b-cloud

(Note: If gemma4:31b-cloud is a custom or typo model name in your agent.py,
replace it with a standard available model like ollama run gemma:7b or update
OLLAMA_MODEL in agent.py accordingly).

Step 3: Add Your Data

Create a folder named papers in the same directory as the Python scripts and
place your research PDF files inside it.

mkdir papers
# Copy your .pdf files into the /papers folder

Step 4: Run the Application

Start the Personal Research Assistant by running the main agent script:

python agent.py

CLI Commands Available During Runtime:

Once the program starts, type the following commands in the prompt:

  - ingest — Scans the papers/ folder and processes all PDFs into the database.
    (Do this first!)
  - list — Shows a list of all papers currently stored in the database.
  - memory — Displays your previous conversation history and sources used.
  - quit — Saves your session and exits the application.
  - Any other text — Treated as a research question to ask the AI.
