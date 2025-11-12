from disable_warnings import disable_warning_messages

disable_warning_messages()

import random
import time
import chromadb
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss
from sklearn.metrics.pairwise import cosine_similarity
import os
from dotenv import load_dotenv

from pdf_extractor import PDFStructureExtractor
from groq import Groq

# Ucitavanje api kljuca .env file
load_dotenv()
GROQ_API_KEY = os.getenv('GROQ_API_KEY')


# Ova klasa indeksira tekst preko binarne kvantizacije vektora sto je brze u slucaju velikog broja vektora
class HierarchilRAGRetriever:
    def __init__(self,
                 db_path: str = "./hierarchical_rag",
                 collection_name: str = "hierarchical_documents",
                 embedding_model: str = "all-MiniLM-L6-v2"):

        # Brži embedding model → za FAISS binarnu pretragu
        self.embedding_model = SentenceTransformer(embedding_model)
        self.embedding_dim = self.embedding_model.get_sentence_embedding_dimension()

        # ChromaDB storage
        self.chroma = chromadb.PersistentClient(path=db_path)
        self.collection = self.chroma.get_or_create_collection(collection_name)

        self.faiss_index = None
        self.faiss_ids = []
        self._next_id = 0

        if self.collection.count() > 0:
            print(f"Ucitano je iz ChromaDB {self.collection.count()} recorda!")
            self._build_faiss_index()

    def add_documents(self, docs: list[str], ids: list[str] | None = None, parent_ids: list[str] | None = None) -> list[
        str]:
        n = len(docs)
        if ids is None:
            ids = [str(i) for i in range(n)]
            self._next_id += n

            # Parent IDs moraju da se generisu kao metapodaci, u formatu parent_name:parent_id
        if parent_ids is not None:
            metadatas = [{"parent_id": f"sub_{parent_id}"} for parent_id in parent_ids]

        print("Generiše embeddings...")

        # 1. Float32 embedding
        float_embeddings = self.embedding_model.encode(docs)

        self.collection.add(documents=docs, embeddings=float_embeddings.tolist(), ids=ids, metadatas=metadatas)

        print(f"Added {len(docs)} documents to ChromaDB")

        self._build_faiss_index()

        return ids

    def _build_faiss_index(self):

        print(f"Kreiranje FAISS HNSW indeksa...")

        # Get all documents from ChromaDB
        results = self.collection.get(include=['embeddings', 'documents'])

        # Provera da li ima embeddinga
        if results['embeddings'] is None or len(results['embeddings']) == 0:
            print("No embeddings in ChromaDB yet. FAISS index will be built after adding documents.")
            return

        # Convert to numpy array
        embeddings = np.array(results['embeddings']).astype('float32')

        # Create FAISS index - HNSW - Hierarchical Navigable Small World
        self.faiss_index = faiss.IndexHNSWFlat(self.embedding_dim, 32,
                                               faiss.METRIC_INNER_PRODUCT)  # M je broj veza po čvoru, veći M znači bolju preciznost ali i sporije pretraživanje

        self.faiss_index.add(embeddings)
        self.doc_id_mapping = results['ids']

        print(f"Kreiran FAISS HNSW index sa {len(embeddings)} vektora")

    def query(self, query: str, top_k: int = 10, parent_top_k: int = 2):

        try:
            # Get query embedding
            query_embedding = self.embedding_model.encode([query]).astype('float32')

            # Search FAISS
            distances, indices = self.faiss_index.search(query_embedding, top_k)

            # Dohvatanje odgovarajućih rečenica/pasusa/dokumenata iz ChromaDB na osnovnu id-jeva koju je vratio FAISS indeks
            doc_ids = [self.doc_id_mapping[idx] for idx in indices[0]]

            # Dohvatanje metapodataka da bi se izvukli parent_id-jevi
            chroma_paragraph_results = self.collection.get(ids=doc_ids, include=['metadatas'])

            # Izvlačenje jedinstvenih parent_id-jeva iz dobijenih pasusa, da ne bude duplikata
            parent_id_set = set()
            parent_ids = []
            for metadata in chroma_paragraph_results['metadatas']:
                if 'parent_id' in metadata:
                    parent_id = metadata['parent_id']
                    if parent_id not in parent_id_set:
                        parent_id_set.add(parent_id)
                        parent_ids.append(parent_id)

                        # Limit to top N parent IDs
                        if len(parent_ids) >= parent_top_k:
                            break

            print(f"Parent IDs za dohvat subsections: {parent_ids}")

            # Sada dohvatamo sve pasuse koji imaju parent_id iz prethodnog skupa
            chroma_results = self.collection.get(
                where={
                    "parent_id": {"$in": parent_ids}
                    # PAZNJA: $in operator se koristi kada se zahteva lista metadata id-jeva!
                },
                include=['documents', 'metadatas']
            )

            # Izvlačenje parent_id-jeva iz metapodataka rezultata
            result_parent_ids = [meta.get('parent_id') for meta in chroma_results['metadatas']]

            return {
                "documents": chroma_results['documents'],
                "ids": chroma_results['ids'],
                "parent_ids": result_parent_ids
            }

        except Exception as e:
            print(f"Query Error: {e}")
            import traceback
            traceback.print_exc()
            raise

    # Dodavanje pasusa iz teksta ekstraktovanog iz PDF knjige
    def add_documents_from_pdf(self, pdf_file_path, num_paragraphs=10):

        pdf_extractor = PDFStructureExtractor(pdf_file_path)
        # end_text = text pri kojem se prekida parsiranje, radi debuga
        # debug_print_level: 0 - no print (ERRORS), 1 - INFO LEVEL, 2 - DEBUG LEVEL
        pdf_extractor.extract_hierarchical(end_text='NO_PATTERN_END_TEXT', debug_print_level=0)

        paragraph_list, paragraph_ids, subsection_ids = pdf_extractor.get_paragraph_with_subsection_ids(
            num_paragraphs=num_paragraphs)

        self.add_documents(paragraph_list, ids=paragraph_ids, parent_ids=subsection_ids)

        return paragraph_list

    # Generisanje odgovora preko LLM-a koristeći Groq servis
    def generate_llm_answer(self, query: str, retrieved_docs: list[str], api_key: str = None,
                          llm_model: str = 'llama-3.3-70b-versatile') -> str:

        context = "\n\n".join(retrieved_docs)

        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": "Answer based on context provided."},
                {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"}
            ],
            model=llm_model,
            temperature=0.7,
            max_tokens=2048
        )

        return response.choices[0].message.content


# ================= USAGE EXAMPLE =================

if __name__ == "__main__":

    hierarchical_rag = HierarchilRAGRetriever()

    items = hierarchical_rag.collection.count()
    print(f"Broj ucitanih embedovanih pasusa iz ChromaDB: {items}")

    if items == 0:
        text_paragraphs = hierarchical_rag.add_documents_from_pdf("data/kosovska_legenda.pdf", num_paragraphs=100)
        print(f"VRACENO {len(text_paragraphs)} pasusa iz PDF-a!")

        items = hierarchical_rag.collection.count()
        print(f"Broj ucitanih embedovanih pasusa u ChromaDB nakon dodavanja iz PDF-a: {items}")

    # Primer 1: Basic retrieval
    print("\n" + "=" * 60)
    print("Primer 1: Osnovni Retrieval")
    print("=" * 60)
    start_time = time.perf_counter()
    question = "Ko je bio Knez Lazar?"
    print(f"Upit: {question}")

    results = hierarchical_rag.query(question, top_k=10, parent_top_k=3)
    print(f"Vreme dohvatanja je {time.perf_counter() - start_time:.4f} s")

    for i in range(len(results['documents'])):
        print(
            f"\nSubsection ID: {results['parent_ids'][i]}, Paragraph ID:{results['ids'][i]},  {results['documents'][i]}")

    # ---------------------------------------

    # Primer 2: Dohvatanje i generisane odgovora preko LLM-a
    print("\n" + "=" * 60)
    print("Primer 2: Generisanje odgovora preko LLM-a")
    print("=" * 60)

    print(f"Upit: {question}")
    retrieved_docs = hierarchical_rag.query(question, top_k=10, parent_top_k=2)

    retrieved_texts = retrieved_docs['documents']

    answer = hierarchical_rag.generate_llm_answer(question, retrieved_texts, api_key=GROQ_API_KEY)
    print(f"Odgovor: {answer}")