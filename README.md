# Agentic System for Policy and Regulation Queries

An intelligent Retrieval-Augmented Generation (RAG) system built with LangChain and LangGraph for querying company rules, regulations, and policies using AI agents.

## Overview

This project implements an agentic RAG system that uses a conversational AI agent to answer questions about company documentation, including rules, regulations, policies, and procedures. The system leverages vector embeddings for efficient document retrieval and an LLM (via Groq) for generating contextual answers.

## Features

- **Modular Architecture**: Clean separation of concerns with dedicated modules for LLM, embeddings, vector store, tools, and agent logic
- **LangGraph Agent**: Intelligent agent that can decide when to retrieve documents and when to respond directly
- **Vector Search**: Uses ChromaDB for efficient semantic search over document chunks
- **Streamlit Web UI**: Modern, interactive web interface for seamless user experience
- **CLI Interface**: Alternative command-line interface for terminal users
- **Document Processing**: Automatic document loading and chunking for optimal retrieval
- **Chat History**: Persistent conversation history within sessions

## Project Structure

```
Agentic_Rag/
├── app.py
├── main.py
├── config.py
├── llm_module.py
├── embeddings_module.py
├── loader_module.py
├── vectorstore_module.py
├── tools_module.py
├── agent_module.py
├── requirements.txt
├── .env
├── dataset/
└── chroma_store/
```

## Prerequisites

- Python 3.8+
- Groq API key

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Agentic_Rag
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Create a `.env` file in the root directory:
```env
GROQ_API_KEY=your_groq_api_key_here
RAG_SOURCE_PATH=/home/junaid/Agentic_Rag/dataset
CHROMA_PERSIST_DIR=./chroma_store
CHROMA_COLLECTION=company_docs
```

## Usage

### Web Interface (Recommended)

Run the Streamlit web application:
```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`. Features include:
- Interactive chat interface
- Persistent chat history
- Configuration status display
- Modern, responsive UI

### Command Line Interface

Alternatively, run the CLI version:
```bash
python main.py
```

The system will start an interactive session where you can ask questions:
```
=== RAG AGENT ===

What is your question: What are the company's leave policies?

=== ANSWER ===
[Agent's response based on retrieved documents]
```

To exit, type `exit` or `quit`.

## How It Works

1. **Document Loading**: Company documents are loaded from the specified source path and split into manageable chunks
2. **Embedding**: Text chunks are converted to vector embeddings using HuggingFace models
3. **Vector Store**: Embeddings are stored in ChromaDB for efficient similarity search
4. **Agent Loop**: 
   - User asks a question
   - Agent decides if it needs to retrieve documents
   - If needed, retrieves relevant chunks using the retriever tool
   - LLM generates a response based on retrieved context
   - Response is displayed to the user

## Components

### LLM Module
Initializes the Groq LLM with the configured API key and system prompt.

### Embeddings Module
Sets up the embedding model for converting text to vectors.

### Loader Module
Handles document loading and splitting into chunks for processing.

### Vector Store Module
Manages ChromaDB for storing and retrieving document embeddings.

### Tools Module
Creates the retriever tool that the agent can use to search company documents.

### Agent Module
Implements the LangGraph state machine for agent decision-making and tool execution.

## Configuration

Key configuration options in config.py:
- GROQ_API_KEY: Your Groq API key
- SOURCE_PATH: Path to company documents directory
- CHROMA_DIR: Directory for ChromaDB persistence
- CHROMA_COLLECTION: Collection name in ChromaDB

