from disable_warnings import disable_warning_messages
disable_warning_messages()

import sys
import io

# Fix encoding for Windows console
try:
    if sys.platform == 'win32':
        sys.stdout.reconfigure(encoding='utf-8')
        sys.stderr.reconfigure(encoding='utf-8')
except:
    pass

import time
import numpy as np
from typing import List, Dict
import os
from dotenv import load_dotenv
from tabulate import tabulate

from chroma_rag import ChromaFAISSRAG
from hierachical_rag import HierarchilRAGRetriever

# Ucitavanje API kljuca
load_dotenv()
GROQ_API_KEY = os.getenv('GROQ_API_KEY')


class RAGBenchmark:
    """
    Benchmark sistem za poredjenje razlicitih RAG pristupa.
    Poredi FAISS FlatL2 vs FAISS HNSW indekse.
    """

    def __init__(self, pdf_path: str, num_paragraphs: int = 100):
        self.pdf_path = pdf_path
        self.num_paragraphs = num_paragraphs
        self.results = []

        print("="*80)
        print("RAG BENCHMARK SISTEM - FAISS FlatL2 vs HNSW")
        print("="*80)

    def setup_rag_systems(self):
        """Inicijalizacija oba RAG sistema"""
        print("\n[1/4] Inicijalizacija RAG sistema...")

        # FlatL2 RAG (ChromaRAG)
        print("\n-> FlatL2 RAG sistem...")
        self.flat_rag = ChromaFAISSRAG(
            persist_directory="./benchmark_flat_db",
            collection_name="flat_documents",
            embedding_model='all-MiniLM-L6-v2',
            use_faiss=True
        )

        # HNSW RAG (HierarchicalRAG)
        print("\n-> HNSW RAG sistem...")
        self.hnsw_rag = HierarchilRAGRetriever(
            db_path="./benchmark_hnsw_db",
            collection_name="hnsw_documents",
            embedding_model="all-MiniLM-L6-v2"
        )

        print("\n✓ RAG sistemi inicijalizovani")

    def load_documents(self):
        """Ucitavanje dokumenata u oba sistema"""
        print(f"\n[2/4] Ucitavanje dokumenata iz PDF-a: {self.pdf_path}")

        # Ucitavanje u FlatL2
        flat_count = self.flat_rag.collection.count()
        if flat_count == 0:
            print(f"\n-> Ucitavanje u FlatL2 RAG ({self.num_paragraphs} pasusa)...")
            start_time = time.perf_counter()
            self.flat_rag.add_documents_from_pdf(self.pdf_path, num_paragraphs=self.num_paragraphs)
            flat_load_time = time.perf_counter() - start_time
            print(f"   Vreme ucitavanja: {flat_load_time:.2f}s")
        else:
            print(f"\n-> FlatL2 RAG vec ima {flat_count} dokumenata")
            flat_load_time = 0

        # Ucitavanje u HNSW
        hnsw_count = self.hnsw_rag.collection.count()
        if hnsw_count == 0:
            print(f"\n-> Ucitavanje u HNSW RAG ({self.num_paragraphs} pasusa)...")
            start_time = time.perf_counter()
            self.hnsw_rag.add_documents_from_pdf(self.pdf_path, num_paragraphs=self.num_paragraphs)
            hnsw_load_time = time.perf_counter() - start_time
            print(f"   Vreme ucitavanja: {hnsw_load_time:.2f}s")
        else:
            print(f"\n-> HNSW RAG vec ima {hnsw_count} dokumenata")
            hnsw_load_time = 0

        print("\n✓ Dokumenti ucitani")

        return {
            'flat_load_time': flat_load_time,
            'hnsw_load_time': hnsw_load_time,
            'flat_count': self.flat_rag.collection.count(),
            'hnsw_count': self.hnsw_rag.collection.count()
        }

    def run_retrieval_benchmark(self, test_queries: List[str], top_k: int = 5, iterations: int = 3):
        """Benchmark za retrieval performanse"""
        print(f"\n[3/4] Benchmark retrieval performansi ({iterations} iteracije po upitu)...")

        benchmark_results = []

        for query_idx, query in enumerate(test_queries, 1):
            print(f"\n[Upit {query_idx}/{len(test_queries)}] {query}")

            # FlatL2 benchmark
            flat_times = []
            for i in range(iterations):
                start = time.perf_counter()
                flat_results = self.flat_rag.retrieve(query, top_k=top_k)
                flat_times.append(time.perf_counter() - start)

            flat_avg_time = np.mean(flat_times) * 1000  # u ms
            flat_std_time = np.std(flat_times) * 1000

            # HNSW benchmark
            hnsw_times = []
            for i in range(iterations):
                start = time.perf_counter()
                hnsw_results = self.hnsw_rag.query(query, top_k=top_k, parent_top_k=2)
                hnsw_times.append(time.perf_counter() - start)

            hnsw_avg_time = np.mean(hnsw_times) * 1000  # u ms
            hnsw_std_time = np.std(hnsw_times) * 1000

            # Speedup
            speedup = flat_avg_time / hnsw_avg_time if hnsw_avg_time > 0 else 0

            benchmark_results.append({
                'query': query[:50] + '...' if len(query) > 50 else query,
                'query_full': query,
                'flat_time_ms': flat_avg_time,
                'flat_std_ms': flat_std_time,
                'hnsw_time_ms': hnsw_avg_time,
                'hnsw_std_ms': hnsw_std_time,
                'speedup': speedup,
                'flat_top_distance': flat_results['distances'][0] if flat_results['distances'] else 0,
                'hnsw_results_count': len(hnsw_results['documents']),
                'flat_documents': flat_results['documents'][:3],  # Top 3 dohvacena dokumenta
                'hnsw_documents': hnsw_results['documents'][:3],  # Top 3 dohvacena dokumenta
                'flat_distances': flat_results['distances'][:3] if 'distances' in flat_results else [],
            })

            print(f"  FlatL2: {flat_avg_time:.2f}ms (±{flat_std_time:.2f}ms)")
            print(f"  HNSW:   {hnsw_avg_time:.2f}ms (±{hnsw_std_time:.2f}ms)")
            print(f"  Speedup: {speedup:.2f}x {'(HNSW brzi)' if speedup > 1 else '(FlatL2 brzi)'}")

        self.results = benchmark_results
        print("\n✓ Retrieval benchmark zavrsen")
        return benchmark_results

    def run_llm_benchmark(self, test_queries: List[str], top_k: int = 5):
        """Benchmark za kompletan RAG pipeline (retrieval + LLM)"""
        print(f"\n[4/4] Benchmark RAG pipeline sa LLM generacijom...")

        llm_results = []

        for query_idx, query in enumerate(test_queries, 1):
            print(f"\n[Upit {query_idx}/{len(test_queries)}] {query}")

            # FlatL2 RAG pipeline
            print("  -> FlatL2 RAG pipeline...")
            start = time.perf_counter()
            flat_response = self.flat_rag.query(query, top_k=top_k, api_key=GROQ_API_KEY)
            flat_total_time = time.perf_counter() - start

            # HNSW RAG pipeline
            print("  -> HNSW RAG pipeline...")
            start = time.perf_counter()
            hnsw_retrieved = self.hnsw_rag.query(query, top_k=top_k, parent_top_k=2)
            hnsw_answer = self.hnsw_rag.generate_llm_answer(
                query,
                hnsw_retrieved['documents'],
                api_key=GROQ_API_KEY
            )
            hnsw_total_time = time.perf_counter() - start

            llm_results.append({
                'query': query[:40] + '...' if len(query) > 40 else query,
                'query_full': query,
                'flat_answer': flat_response['answer'],
                'hnsw_answer': hnsw_answer,
                'flat_total_time': flat_total_time,
                'hnsw_total_time': hnsw_total_time,
                'flat_sources_count': len(flat_response['sources']),
                'hnsw_sources_count': len(hnsw_retrieved['documents']),
                'flat_sources': flat_response['sources'][:3],
                'hnsw_sources': hnsw_retrieved['documents'][:3]
            })

            print(f"  FlatL2: {flat_total_time:.2f}s (ukupno)")
            print(f"  HNSW:   {hnsw_total_time:.2f}s (ukupno)")

        self.llm_results = llm_results
        print("\n✓ LLM benchmark zavrsen")
        return llm_results

    def display_results(self):
        """Prikaz rezultata u tabelama"""
        print("\n" + "="*80)
        print("REZULTATI BENCHMARKA")
        print("="*80)

        if not self.results:
            print("Nema rezultata za prikaz!")
            return

        # Tabela retrieval performansi
        print("\n1. RETRIEVAL PERFORMANSE (vreme pretrage)")
        print("-" * 80)

        table_data = []
        for r in self.results:
            table_data.append([
                r['query'],
                f"{r['flat_time_ms']:.2f}ms",
                f"{r['hnsw_time_ms']:.2f}ms",
                f"{r['speedup']:.2f}x",
                "HNSW" if r['speedup'] > 1 else "FlatL2"
            ])

        headers = ["Upit", "FlatL2", "HNSW", "Speedup", "Brzi"]
        print(tabulate(table_data, headers=headers, tablefmt="grid"))

        # Statistika
        avg_flat = np.mean([r['flat_time_ms'] for r in self.results])
        avg_hnsw = np.mean([r['hnsw_time_ms'] for r in self.results])
        avg_speedup = np.mean([r['speedup'] for r in self.results])

        print(f"\nPROSECNE VREDNOSTI:")
        print(f"  FlatL2:  {avg_flat:.2f}ms")
        print(f"  HNSW:    {avg_hnsw:.2f}ms")
        print(f"  Speedup: {avg_speedup:.2f}x")

        # Zaključak
        print(f"\n{'='*80}")
        if avg_speedup > 1.1:
            print(f"ZAKLJUCAK: HNSW je {avg_speedup:.2f}x brzi od FlatL2 za ove upite")
        elif avg_speedup < 0.9:
            print(f"ZAKLJUCAK: FlatL2 je {1/avg_speedup:.2f}x brzi od HNSW za ove upite")
        else:
            print(f"ZAKLJUCAK: Oba pristupa imaju slicne performanse (razlika < 10%)")
        print(f"{'='*80}\n")

    def display_answer_comparison(self, num_queries: int = 3):
        """Prikaz uporednih odgovora za svaki upit"""
        print("\n" + "="*80)
        print("2. POREDJENJE DOHVACENIH DOKUMENATA")
        print("="*80)

        if not self.results:
            print("Nema rezultata za prikaz!")
            return

        for idx, r in enumerate(self.results[:num_queries], 1):
            print(f"\n{'─'*80}")
            print(f"UPIT {idx}: {r['query_full']}")
            print(f"{'─'*80}")

            # FlatL2 rezultati
            print(f"\n[FlatL2] Top 3 dohvacena dokumenta:")
            print(f"Vreme: {r['flat_time_ms']:.2f}ms")
            print()
            for i, doc in enumerate(r['flat_documents'], 1):
                distance = r['flat_distances'][i-1] if i-1 < len(r['flat_distances']) else 'N/A'
                doc_preview = doc[:150] + '...' if len(doc) > 150 else doc
                print(f"  {i}. [Distance: {distance:.4f}]")
                print(f"     {doc_preview}")
                print()

            # HNSW rezultati
            print(f"[HNSW] Top 3 dohvacena dokumenta:")
            print(f"Vreme: {r['hnsw_time_ms']:.2f}ms")
            print()
            for i, doc in enumerate(r['hnsw_documents'], 1):
                doc_preview = doc[:150] + '...' if len(doc) > 150 else doc
                print(f"  {i}. {doc_preview}")
                print()

            # Analiza preklapanja
            flat_set = set(r['flat_documents'])
            hnsw_set = set(r['hnsw_documents'])
            overlap = len(flat_set.intersection(hnsw_set))
            overlap_pct = (overlap / 3) * 100 if len(flat_set) > 0 else 0

            print(f"[ANALIZA] Preklapanje: {overlap}/3 dokumenata ({overlap_pct:.0f}%)")
            if overlap == 3:
                print("          ✓ Identični rezultati")
            elif overlap >= 2:
                print("          ≈ Veoma slični rezultati")
            elif overlap == 1:
                print("          ~ Delimično slični rezultati")
            else:
                print("          ✗ Potpuno različiti rezultati")

        print(f"\n{'='*80}\n")

    def display_llm_comparison(self):
        """Prikaz uporednih LLM odgovora"""
        print("\n" + "="*80)
        print("3. POREDJENJE LLM ODGOVORA (RAG Pipeline)")
        print("="*80)

        if not hasattr(self, 'llm_results') or not self.llm_results:
            print("Nema LLM rezultata za prikaz!")
            return

        for idx, r in enumerate(self.llm_results, 1):
            print(f"\n{'━'*80}")
            print(f"UPIT {idx}: {r['query_full']}")
            print(f"{'━'*80}")

            # Performanse
            print(f"\n[PERFORMANSE]")
            print(f"  FlatL2: {r['flat_total_time']:.2f}s | Izvora: {r['flat_sources_count']}")
            print(f"  HNSW:   {r['hnsw_total_time']:.2f}s | Izvora: {r['hnsw_sources_count']}")
            speedup = r['flat_total_time'] / r['hnsw_total_time'] if r['hnsw_total_time'] > 0 else 1
            print(f"  Speedup: {speedup:.2f}x {'(HNSW brzi)' if speedup > 1 else '(FlatL2 brzi)'}")

            # FlatL2 odgovor
            print(f"\n[FlatL2 ODGOVOR]")
            print(f"{'-'*80}")
            # Wrap text to 80 characters
            answer_lines = self._wrap_text(r['flat_answer'], 80)
            for line in answer_lines:
                print(line)

            # HNSW odgovor
            print(f"\n[HNSW ODGOVOR]")
            print(f"{'-'*80}")
            answer_lines = self._wrap_text(r['hnsw_answer'], 80)
            for line in answer_lines:
                print(line)

            # Analiza
            print(f"\n[ANALIZA]")
            flat_len = len(r['flat_answer'])
            hnsw_len = len(r['hnsw_answer'])
            print(f"  Duzina odgovora: FlatL2={flat_len} karaktera, HNSW={hnsw_len} karaktera")

            # Simple similarity check
            flat_words = set(r['flat_answer'].lower().split())
            hnsw_words = set(r['hnsw_answer'].lower().split())
            common_words = flat_words.intersection(hnsw_words)
            similarity = len(common_words) / max(len(flat_words), len(hnsw_words)) * 100 if flat_words or hnsw_words else 0
            print(f"  Slicnost odgovora: {similarity:.1f}% (zajednicke reci)")

        print(f"\n{'='*80}\n")

    def _wrap_text(self, text: str, width: int = 80) -> List[str]:
        """Wrap text to specified width"""
        words = text.split()
        lines = []
        current_line = ""

        for word in words:
            if len(current_line) + len(word) + 1 <= width:
                current_line += word + " "
            else:
                if current_line:
                    lines.append(current_line.rstrip())
                current_line = word + " "

        if current_line:
            lines.append(current_line.rstrip())

        return lines


def main():
    """Glavni benchmark program"""

    # Konfiguracija
    PDF_PATH = "data/kosovska_legenda.pdf"
    NUM_PARAGRAPHS = 100

    # Test upiti
    test_queries = [
        "Ko je bio Knez Lazar?",
        "Sta se desilo na Kosovu 1389.?",
        "Ko je Milos Obilic?",
        "Ko su bili glavni junaci u Kosovskom boju?",
    ]

    # Za LLM benchmark koristimo samo prva 2 upita (zbog API troskova i token limita)
    llm_test_queries = test_queries[:2]

    # Kreiranje benchmark sistema
    benchmark = RAGBenchmark(PDF_PATH, NUM_PARAGRAPHS)

    # Pokretanje benchmarka
    benchmark.setup_rag_systems()
    load_stats = benchmark.load_documents()

    # Retrieval benchmark
    retrieval_results = benchmark.run_retrieval_benchmark(test_queries, top_k=5, iterations=5)

    # LLM benchmark - generisanje odgovora sa LLM
    llm_results = None
    if GROQ_API_KEY:
        try:
            llm_results = benchmark.run_llm_benchmark(llm_test_queries, top_k=5)
        except Exception as e:
            print(f"\n{'='*80}")
            print(f"GRESKA pri LLM benchmark-u: {e}")
            print("Nastavljam sa prik azом rezultata bez LLM odgovora...")
            print(f"{'='*80}")
    else:
        print("\n" + "="*80)
        print("UPOZORENJE: GROQ_API_KEY nije pronadjen u .env fajlu!")
        print("LLM benchmark se preskace.")
        print("="*80)

    # Prikaz rezultata
    benchmark.display_results()

    # Prikaz uporednih odgovora (retrieval)
    benchmark.display_answer_comparison(num_queries=3)

    # Prikaz LLM odgovora
    if llm_results:
        benchmark.display_llm_comparison()

    print(f"\n{'='*80}")
    print("DODATNE INFORMACIJE:")
    print(f"{'='*80}")
    print(f"PDF fajl:              {PDF_PATH}")
    print(f"Broj dokumenata:       FlatL2={load_stats['flat_count']}, HNSW={load_stats['hnsw_count']}")
    print(f"Embedding model:       all-MiniLM-L6-v2 (384 dimenzije)")
    print(f"FAISS indeksi:         FlatL2 (egzaktna pretraga) vs HNSW (aproksimativna)")
    print(f"Broj test upita:       {len(test_queries)}")
    print(f"Top-K rezultata:       5")
    print(f"Iteracije po upitu:    5")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
