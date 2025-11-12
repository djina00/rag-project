from disable_warnings import disable_warning_messages

disable_warning_messages()

import random
import time
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from typing import List, Dict, Optional
from datetime import datetime
import json
import os
from dotenv import load_dotenv

from pdf_extractor import PDFStructureExtractor

# Ucitavanje api kljuca .env file
load_dotenv()
GROQ_API_KEY = os.getenv('GROQ_API_KEY')


class ChromaFAISSRAG:
    """
    - ChromaDB: Persistent vector storage with metadata
    - FAISS: Fast similarity search indexing
    - Groq: LLM provajder
    """

    #   Argumenti
    #   persist_directory: ChromaDB folder
    #   collection_name: Naziv kolekcije recenica/pasusa/dokumenata
    #   embedding_model: Sentence transformer model
    #   use_faiss: Da li se koristi FAISS indeks

    def __init__(self,
                 persist_directory: str = "./chroma_db",
                 collection_name: str = "documents",
                 embedding_model: str = 'all-MiniLM-L6-v2',
                 llm_model: str = 'llama-3.3-70b-versatile',
                 use_faiss: bool = True):

        # Initialize embedding model
        self.embedding_model = SentenceTransformer(embedding_model)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()

        # LLM Model
        self.llm_model = llm_model

        # Inicijalizacija ChromaDB with persistence
        self.chroma_client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )

        # Get or create collection
        try:
            self.collection = self.chroma_client.get_collection(collection_name)
            print(f"Loaded existing collection: {collection_name}")
        except:
            self.collection = self.chroma_client.create_collection(
                name=collection_name,
                metadata={"description": "RAG document store"}
            )
            print(f"Created new collection: {collection_name}")

        # FAISS index
        self.use_faiss = use_faiss
        self.faiss_index = None
        self.doc_id_mapping = []  # Maps FAISS index to ChromaDB IDs

        if use_faiss:
            self._build_faiss_index()

    # Build or rebuild FAISS index from ChromaDB

    def _build_faiss_index(self):

        # Get all documents from ChromaDB
        results = self.collection.get(include=['embeddings', 'documents'])

        # Provera da li ima embeddinga
        if results['embeddings'] is None or len(results['embeddings']) == 0:
            print("No embeddings in ChromaDB yet. FAISS index will be built after adding documents.")
            return

        # Convert to numpy array
        embeddings = np.array(results['embeddings']).astype('float32')

        # Create FAISS index
        self.faiss_index = faiss.IndexFlatL2(self.embedding_dim)

        self.faiss_index.add(embeddings)
        self.doc_id_mapping = results['ids']

        print(f"FAISS index built with {len(embeddings)} vectors")

    # Dodavanje recenica/pasusa/tekstualnih dokumenata u ChromaDB i ažuriranje FAISS indeksa
    # - documents: Lista recenica/pasusa/tekstualnih dokumenata
    # - ids: Opciona lista jedinstvenih ID-jeva za tekstualne dokumente

    def add_documents(self, documents: List[str], ids: Optional[List[str]] = None):

        # Generisanje ID-jeva ako nisu dostavljeni
        if ids is None:
            ids = [str(i) for i in range(len(documents))]

        # Generisanje embeddinga
        embeddings = self.embedding_model.encode(documents).tolist()

        # Dodavanje u ChromaDB
        self.collection.add(documents=documents, embeddings=embeddings, ids=ids)

        print(f"Added {len(documents)} documents to ChromaDB")

        # Rebuild FAISS index
        if self.use_faiss:
            self._build_faiss_index()

    # Dohvatanje sličnih tekstualnih recenica, direktno korišćenjem ChromaDB
    # - query: Tekstualni upit
    # - top_k: Broj rezultata, tj. najsličnijih rečenica/pasusa/dokumenata

    def retrieve_with_chromadb(self, query: str, top_k: int = 3) -> Dict:

        query_embedding = self.embedding_model.encode([query]).tolist()

        results = self.collection.query(query_embeddings=query_embedding, n_results=top_k,
                                        include=['documents', 'distances'])

        return {"documents": results['documents'][0],
                "distances": results['distances'][0]
                }

    # Dohvatanje sličnih tekstualnih recenica, korišćenjem FAISS indeksa
    # - query: Tekstualni upit
    # - top_k: Broj rezultata, tj. najsličnijih rečenica/pasusa/dokumenata

    def retrieve_with_faiss(self, query: str, top_k: int = 3) -> Dict:

        if not self.faiss_index:
            print("FAISS index not available. Using ChromaDB instead.")
            return self.retrieve_with_chromadb(query, top_k)

        # Get query embedding
        query_embedding = self.embedding_model.encode([query]).astype('float32')

        # Search FAISS
        distances, indices = self.faiss_index.search(query_embedding, top_k)

        # Dohvatanje odgovarajućih rečenica/pasusa/dokumenata iz ChromaDB na osnovnu id-jeva koju je vratio FAISS indeks
        doc_ids = [self.doc_id_mapping[idx] for idx in indices[0]]
        chroma_results = self.collection.get(ids=doc_ids, include=['documents'])

        return {
            "documents": chroma_results['documents'],
            "distances": distances[0].tolist(),
            "ids": doc_ids
        }

    # Automatsko dohvatanje sličnog teksta ili preko FAISS-a ako se koristi, ili preko ChromaDB
    # - query: Tekstualni upit
    # - top_k: Broj rezultata, tj. najsličnijih rečenica/pasusa/dokumenata
    # - use_faiss: Forsiranje FAISS-a ili ChromaDB (None = auto)

    def retrieve(self, query: str, top_k: int = 3, use_faiss: Optional[bool] = None) -> Dict:

        if use_faiss is None:
            use_faiss = self.use_faiss and self.faiss_index is not None

        if use_faiss:
            return self.retrieve_with_faiss(query, top_k)
        else:
            return self.retrieve_with_chromadb(query, top_k)

    #  Delete documents by IDs

    def delete_documents(self, ids: List[str] = None):

        if ids is not None:
            self.collection.delete(ids=ids)
        else:
            self.collection.delete(where={})

        # Rebuild FAISS
        if self.use_faiss:
            self._build_faiss_index()

        print(f"Deleted {len(ids)} documents")

    # Update a document
    def update_document(self, doc_id: str, document: str):

        embedding = self.embedding_model.encode([document]).tolist()

        update_data = {
            "ids": [doc_id],
            "documents": [document],
            "embeddings": embedding
        }

        self.collection.update(**update_data)

        # Rebuild FAISS
        if self.use_faiss:
            self._build_faiss_index()

    # Vraćanje statistike
    def get_collection_stats(self) -> Dict:

        count = self.collection.count()

        return {
            "total_documents": count,
            "faiss_enabled": self.use_faiss,
            "faiss_index_size": len(self.doc_id_mapping) if self.faiss_index else 0,
            "embedding_dimension": self.embedding_dim
        }

    # ---- Generisanje odgovora preko LLM-a koristeći Groq servis
    def generate_llm_answer(self, query: str, retrieved_docs: List[str], api_key: str = None) -> str:

        from groq import Groq

        context = "\n\n".join(retrieved_docs)

        client = Groq(api_key=api_key)
        model = self.llm_model
        # model='openai/gpt-oss-20b',

        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "Answer based on context provided."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"}
            ],
            model=model,
            temperature=0.7,
            max_tokens=2048
        )

        return response.choices[0].message.content

    # Kompletan RAG pipeline
    def query(self, question: str, top_k: int = 3, api_key: str = None) -> Dict:

        # Dohvatanje sličnih rečenica/pasusa/dokumenata
        results = self.retrieve(question, top_k)

        # Generisanje odgovora
        answer = self.generate_llm_answer(question, results['documents'], api_key=api_key)

        return {
            "question": question,
            "answer": answer,
            "sources": results['documents'],
            "relevance_scores": results['distances']
        }

    # Dodavanje pasusa iz teksta ekstraktovanog iz PDF knjige
    def add_documents_from_pdf(self, pdf_file_path, num_paragraphs=10):

        pdf_extractor = PDFStructureExtractor(pdf_file_path)
        # end_text = text pri kojem se prekida parsiranje, radi debuga
        # debug_print_level: 0 - no print (ERRORS), 1 - INFO LEVEL, 2 - DEBUG LEVEL
        pdf_extractor.extract_hierarchical(end_text='NO_PATTERN_END_TEXT', debug_print_level=0)
        text_paragraphs = pdf_extractor.get_paragraph_list(num_paragraphs=num_paragraphs)

        self.add_documents(text_paragraphs)

        return text_paragraphs


# ==================== PRIMER KORIŠĆENJA ====================

if __name__ == "__main__":

    # Initialize RAG system
    rag = ChromaFAISSRAG(
        persist_directory="./my_rag_db",
        collection_name="dbms_knjiga",
        # embedding_model: str = 'intfloat/e5-base-v2',
        use_faiss=True
    )

    items = rag.collection.count()
    print(f"Broj ucitanih embedovanih pasusa iz ChromaDB: {items}")

    if items == 0:
        text_paragraphs = rag.add_documents_from_pdf("data/kosovska_legenda.pdf", num_paragraphs=100)
        print(f"VRACENO {len(text_paragraphs)} pasusa iz PDF-a!")

        random_idx = random.randint(0, len(text_paragraphs) - 1)
        print(
            f"Dohvaćeno je {len(text_paragraphs)} paragrafa iz PDF-a\nPrimer paragrafa: {text_paragraphs[random_idx][:80]}")

        items = rag.collection.count()
        print(f"Broj ucitanih embedovanih pasusa u ChromaDB nakon dodavanja iz PDF-a: {items}")

    # Primer 1: Basic retrieval
    print("\n" + "=" * 60)
    print("Primer 1: Osnovni Retrieval")
    print("=" * 60)
    start_time = time.perf_counter()
    question = "Ko je bio Knez Lazar?"
    print(f"Upit: {question}")

    results = rag.retrieve(question, top_k=3)
    print(f"Vreme dohvatanja je {time.perf_counter() - start_time} s")

    for i, doc in enumerate(results['documents']):
        print(f"\n{i + 1}. {doc}")
        print(f"   Distance: {results['distances'][i]:.4f}")

    # ---------------------------------------

    # Primer 2: Dohvatanje i generisane odgovora preko LLM-a
    print("\n" + "=" * 60)
    print("Primer 2: Generisanje odgovora preko LLM-a")
    print("=" * 60)

    print(f"Upit: {question}")
    answer = rag.query(question, top_k=5, api_key=GROQ_API_KEY)
    print(f"Odgovor: {answer['answer']}")
