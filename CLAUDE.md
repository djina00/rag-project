# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a RAG (Retrieval-Augmented Generation) system that combines ChromaDB for persistent vector storage, FAISS for fast similarity search, and Groq LLM for answer generation. The system extracts structured content from PDF documents and enables semantic search and question-answering.

## Development Commands

### Running the Main RAG System
```bash
python chroma_rag.py
```

### Testing PDF Extraction Only
```bash
python pdf_extractor.py
```

### Python Environment
- Python 3.11.9 is used
- Virtual environment located in `.venv/`
- Activate with: `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (Unix)

## Architecture

### Core Components

**chroma_rag.py** - Main RAG system (`ChromaFAISSRAG` class)
- Orchestrates the entire RAG pipeline
- Integrates ChromaDB (persistent storage), FAISS (fast search), and Groq LLM
- Key methods:
  - `add_documents()` - Add text documents with automatic embedding
  - `retrieve()` - Semantic search using FAISS or ChromaDB
  - `query()` - Complete RAG pipeline (retrieve + LLM generation)
  - `add_documents_from_pdf()` - Load and embed PDF paragraphs

**pdf_extractor.py** - PDF structure extraction (`PDFStructureExtractor` class)
- Uses PyMuPDF (fitz) for fast, reliable PDF parsing
- Extracts hierarchical document structure (sections, subsections, paragraphs)
- Font size-based heading detection via `_get_heading_level()`
- Handles multi-line headings and paragraph boundary detection
- The `extract_hierarchical()` method is the main entry point

**disable_warnings.py** - Warning suppression utility
- MUST be imported BEFORE any ML libraries
- Configures environment variables for TensorFlow, Transformers, etc.
- Redirects stderr to suppress protobuf errors

### Data Flow

1. PDF → `PDFStructureExtractor.extract_hierarchical()` → structured paragraphs
2. Paragraphs → `add_documents()` → SentenceTransformer embeddings → ChromaDB + FAISS index
3. Query → `retrieve()` → FAISS similarity search → relevant paragraphs
4. Query + paragraphs → `generate_llm_answer()` → Groq LLM → final answer

### Dependencies

Key libraries:
- `chromadb` - Vector database with persistence
- `faiss-cpu` - Fast similarity search indexing
- `sentence-transformers` - Text embedding generation (default: 'all-MiniLM-L6-v2')
- `groq` - LLM API client (default model: 'llama-3.3-70b-versatile')
- `PyMuPDF` (fitz) - PDF text extraction
- `unstructured` - Alternative PDF parsing (currently unused in main flow)

### Configuration

**ChromaDB Storage:**
- Default persist directory: `./chroma_db/` (configurable)
- Collection name: `"documents"` (configurable)

**Embedding Model:**
- Default: `'all-MiniLM-L6-v2'` from SentenceTransformers
- Can be changed in `ChromaFAISSRAG.__init__(embedding_model=...)`

**FAISS Index:**
- Auto-built from ChromaDB embeddings
- Uses `IndexFlatL2` (L2 distance)
- Rebuilds automatically when documents are added/updated/deleted

**Groq API:**
- API key stored in `GROQ_API_KEY` variable (chroma_rag.py:19)
- WARNING: API key is currently hardcoded - should be moved to environment variable

## Important Notes

### PDF Extraction Specifics

The `_get_heading_level()` function uses hardcoded font size thresholds (15.5, 14.9, 11.9, 10.9). These may need adjustment for different PDF formats:
- Level 0: font_size > 15.5 (main section numbers)
- Level 1: font_size > 14.9 (main section titles)
- Level 2: font_size > 11.9 (subsection titles)
- Level 3: font_size > 10.9 (normal text)
- Level 4: font_size ≤ 10.9 (headers/footers)

### Warning Suppression

Always import `disable_warnings` FIRST in any new script that uses ML libraries:
```python
from disable_warnings import disable_warning_messages
disable_warning_messages()
# Then import tensorflow, transformers, etc.
```

### Persistence

ChromaDB automatically persists to disk. The database is loaded on initialization if it exists:
- Existing collection: Loads embeddings and rebuilds FAISS index
- New collection: Creates empty collection ready for documents

### FAISS vs ChromaDB Retrieval

- FAISS: Faster for large datasets (1000+ documents)
- ChromaDB: Simpler, no separate indexing needed
- Both use same underlying embeddings and return equivalent results
- Toggle with `use_faiss` parameter in `ChromaFAISSRAG.__init__()`

## Security Considerations

- API key is hardcoded in chroma_rag.py:19 - should use environment variable
- Consider adding `.env` file for secrets management
- Add `.env` to `.gitignore` if not already present
