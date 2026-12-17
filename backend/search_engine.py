import gc
import json
import os
import pickle
import re
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import google.generativeai as genai
import numpy as np
import pandas as pd
import scipy.sparse as sp
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer


class DataNotFoundError(Exception):
    """Raised when required RAG index files are missing."""


# Built-in bilingual bridge so English queries also retrieve Tamil verses offline/without Gemini
EN_TO_TA_LEXICON = {
    "silappatikaram": "சிலப்பதிகாரம் சிலம்பு புகார் மதுரை",
    "silapathikaaram": "சிலப்பதிகாரம் சிலம்பு",
    "manimegalai": "மணிமேகலை துறவு அமுதசுரபி",
    "manimegala": "மணிமேகலை",
    "kannagi": "கண்ணகி பத்தினி",
    "kovalan": "கோவலன்",
    "madhavi": "மாதவி ஆடல்",
    "madurai": "மதுரை கூடல் பாண்டியன்",
    "puhar": "புகார் காவிரிப்பூம்பட்டினம்",
    "poompuhar": "புகார் காவிரிப்பூம்பட்டினம்",
    "vanji": "வஞ்சி சேரன்",
    "kanchipuram": "காஞ்சி காஞ்சிபுரம்",
    "manipallavam": "மணிபல்லவம் தீவு",
    "anklet": "சிலம்பு மணி பரல்",
    "silambu": "சிலம்பு",
    "burn": "எரி தீ அழல் நெருப்பு வஞ்சினம்",
    "burnt": "எரி எரித்த தீ அழல் வஞ்சினம்",
    "fire": "தீ அழல் நெருப்பு எரி",
    "hungry": "பசி பிணி உணவு அன்னம்",
    "hunger": "பசி பிணி உணவு",
    "famine": "பசி பஞ்சம் மழை உணவு அமுதசுரபி",
    "food": "உணவு அன்னம் பிச்சை அமுதசுரபி",
    "distribute": "அன்னம் அளித்த உணவு பசி",
    "distributing": "அன்னம் அளித்த உணவு பசி",
    "relief": "பசி பிணி தீர்த்த",
    "bowl": "அமுதசுரபி பாத்திரம் பிட்சாபாத்திரம்",
    "amudhasurabi": "அமுதசுரபி பாத்திரம்",
    "aputhran": "ஆபுத்திரன்",
    "athirai": "ஆதிரை",
    "kayasandikai": "காயசண்டிகை",
    "udayakumaran": "உதயகுமரன்",
    "aravana": "அறவண அடிகள்",
    "buddhist": "புத்த பௌத்த பௌத்தம் தருமம்",
    "buddhism": "புத்த பௌத்த பௌத்தம் தருமம்",
    "nun": "துறவு துறவி பௌத்தப்பள்ளி மாதவி",
    "renunciation": "துறவு அறம் பௌத்தப்பள்ளி",
    "transition": "துறவு பௌத்தப்பள்ளி ஆடல்",
    "dancer": "ஆடல் நடனம் கூத்து அரங்கேற்று",
    "dance": "ஆடல் நடனம் கூத்து",
    "king": "அரசன் வேந்தன் மன்னன்",
    "pandya": "பாண்டியன் நெடுஞ்செழியன்",
    "nedunchezhiyan": "நெடுஞ்செழியன் பாண்டியன்",
    "senguttuvan": "செங்குட்டுவன் சேரன்",
    "chastity": "கற்பு பத்தினி",
    "justice": "நீதி வழக்கு செங்கோல்",
    "death": "இறப்பு கொலை உயிர்",
    "killed": "கொலை கொன்ற",
    "ilango": "இளங்கோவடிகள்",
    "sattanar": "சாத்தனார் சீத்தலை",
    "compassion": "அருள் கருணை அறம் பசி",
}


class TwinEpicsSearchEngine:
    def __init__(self, data_dir="data"):
        self.data_dir = data_dir
        os.makedirs(self.data_dir, exist_ok=True)

        self.chunks_path = os.path.join(self.data_dir, "chunks.parquet")
        self.tfidf_mat_path = os.path.join(self.data_dir, "tfidf_matrix.npz")
        self.tfidf_vec_path = os.path.join(self.data_dir, "tfidf_vectorizer.pkl")
        self.bm25_path = os.path.join(self.data_dir, "bm25.pkl")

        self._validate_data_files()
        self._load_assets()
        self._init_models()
        gc.collect()

    def _validate_data_files(self):
        if not os.path.exists(self.chunks_path):
            raise DataNotFoundError(
                f"Required data file missing in '{self.data_dir}/': chunks.parquet. "
                "Run 'python build_index.py' from the backend directory to generate index assets."
            )

    def _load_assets(self):
        print("Loading lightweight search engine assets...")
        self.chunks_df = pd.read_parquet(self.chunks_path)
        self.chunks_df = self.chunks_df.dropna(subset=["text"]).reset_index(drop=True)

        if "word_count" not in self.chunks_df.columns:
            self.chunks_df["word_count"] = (
                self.chunks_df["text"].astype(str).str.split().str.len().astype("int32")
            )
        if "entities" not in self.chunks_df.columns:
            self.chunks_df["entities"] = "none"
        if "verse_ref" not in self.chunks_df.columns:
            self.chunks_df["verse_ref"] = self.chunks_df.apply(
                lambda r: f"{self._format_epic(r['epic'])} · Kaathai {r['kaathai']}", axis=1
            )

        # Compact NumPy metadata arrays for zero-copy filtering during queries
        self.epic_lower = self.chunks_df["epic"].astype(str).str.lower().to_numpy()
        self.word_counts = self.chunks_df["word_count"].fillna(0).astype("int32").to_numpy()
        self.entities_list = (
            self.chunks_df["entities"].fillna("none").astype(str).str.lower().tolist()
        )
        self.texts_list = self.chunks_df["text"].astype(str).tolist()

        # Load or rebuild BM25 sparse index (compact format without redundant tok_corpus)
        if os.path.exists(self.bm25_path):
            try:
                with open(self.bm25_path, "rb") as f:
                    bm25_data = pickle.load(f)
                if isinstance(bm25_data, dict) and "bm25" in bm25_data:
                    self.bm25_index = bm25_data["bm25"]
                else:
                    self.bm25_index = bm25_data
            except Exception as e:
                print(f"Error loading BM25 index: {e}. Rebuilding...")
                self._rebuild_bm25()
        else:
            self._rebuild_bm25()

        # Load or rebuild char-ngram TF-IDF matrix (float32 CSR for low RAM & Tamil morphology)
        if os.path.exists(self.tfidf_mat_path) and os.path.exists(self.tfidf_vec_path):
            try:
                self.tfidf_matrix = sp.load_npz(self.tfidf_mat_path).astype(np.float32)
                with open(self.tfidf_vec_path, "rb") as f:
                    self.tfidf_vectorizer = pickle.load(f)
                if self.tfidf_matrix.shape[0] != len(self.chunks_df):
                    raise ValueError("TF-IDF row count mismatch with chunks.parquet")
            except Exception as e:
                print(f"Error loading TF-IDF assets: {e}. Rebuilding...")
                self._rebuild_tfidf()
        else:
            self._rebuild_tfidf()

        self.dimension = int(self.tfidf_matrix.shape[1])

    def _rebuild_bm25(self):
        print("Rebuilding compact BM25 sparse index...")
        tokenized_corpus = [self.tokenize_tamil(doc) for doc in self.texts_list]
        self.bm25_index = BM25Okapi(tokenized_corpus)
        del tokenized_corpus
        with open(self.bm25_path, "wb") as f:
            pickle.dump(self.bm25_index, f, protocol=pickle.HIGHEST_PROTOCOL)

    def _rebuild_tfidf(self):
        print("Rebuilding compact char-ngram TF-IDF index...")
        self.tfidf_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            max_features=40000,
            sublinear_tf=True,
            dtype=np.float32,
        )
        self.tfidf_matrix = self.tfidf_vectorizer.fit_transform(self.texts_list).astype(np.float32)
        sp.save_npz(self.tfidf_mat_path, self.tfidf_matrix)
        with open(self.tfidf_vec_path, "wb") as f:
            pickle.dump(self.tfidf_vectorizer, f, protocol=pickle.HIGHEST_PROTOCOL)

    def _init_models(self):
        self.gemini_configured = False
        self.gemini_model = None

        api_key = os.environ.get("GEMINI_API_KEY")
        if api_key and api_key != "your_gemini_api_key_here":
            genai.configure(api_key=api_key)
            self.gemini_model = genai.GenerativeModel("gemini-2.5-flash")
            self.gemini_configured = True
            print("Gemini API initialized.")
        else:
            print("GEMINI_API_KEY not set. Answers will use extractive synthesis.")

        print(f"Twin Epics Search Engine ready ({len(self.chunks_df)} chunks, lightweight hybrid mode).")

    @staticmethod
    def _format_epic(epic_name: str) -> str:
        low = str(epic_name).strip().lower()
        if low == "silappatikaram":
            return "Silappatikaram"
        if low == "manimegalai":
            return "Manimegalai"
        return str(epic_name).strip().title()

    @staticmethod
    def tokenize_tamil(text: str) -> list:
        if not isinstance(text, str):
            return []
        text = re.sub(r"[^\u0B80-\u0BFFa-zA-Z0-9\s]", " ", text)
        return [t for t in text.lower().split() if len(t) > 1]

    def _lexicon_expand(self, query: str) -> list:
        tokens = self.tokenize_tamil(query)
        tamil_terms = []
        for tok in tokens:
            if tok in EN_TO_TA_LEXICON:
                tamil_terms.extend(EN_TO_TA_LEXICON[tok].split())
            elif any("\u0B80" <= ch <= "\u0BFF" for ch in tok):
                tamil_terms.append(tok)
        return list(dict.fromkeys(tamil_terms))

    def _heuristic_intent(self, query: str) -> str:
        query_lower = query.lower()
        sil_keywords = [
            "silappatikaram", "silapathikaaram", "kovalan", "kannagi",
            "madurai", "silambu", "anklet", "pattini", "nedunchezhiyan",
            "puhar", "poompuhar", "ilango", "karpu", "chastity", "senguttuvan",
            "சிலப்பதிகாரம்", "கண்ணகி", "கோவலன்", "மதுரை", "சிலம்பு", "புகார்",
        ]
        mani_keywords = [
            "manimegalai", "manimegala", "bowl", "amudhasurabi",
            "buddhist", "nun", "kanchipuram", "manipallavam",
            "udayakumaran", "aravana", "karuna", "compassion", "aputhran",
            "famine", "hungry", "athirai",
            "மணிமேகலை", "அமுதசுரபி", "ஆபுத்திரன்", "உதயகுமரன்", "அறவண", "பசி",
        ]
        has_sil = any(kw in query_lower for kw in sil_keywords)
        has_mani = any(kw in query_lower for kw in mani_keywords)

        if has_sil and has_mani:
            return "Both"
        if has_sil:
            return "Silappatikaram"
        if has_mani:
            return "Manimegalai"
        return "Both"

    def analyze_query(self, query: str):
        """
        Single-call intent classification + English-to-Tamil literary keyword expansion.
        Falls back cleanly to heuristic intent + bilingual lexicon if Gemini is unavailable.
        """
        lexicon_terms = self._lexicon_expand(query)
        heuristic_intent = self._heuristic_intent(query)

        if self.gemini_configured and self.gemini_model:
            prompt = (
                "You are a classical Tamil literature routing assistant for Silappatikaram and Manimegalai.\n"
                "For the user query below, return ONLY valid JSON with two fields:\n"
                '1. "intent": exactly one of "Silappatikaram", "Manimegalai", or "Both"\n'
                '2. "tamil_terms": an array of 6 to 10 relevant Tamil words/names/literary concepts '
                "(e.g. character names, cities, objects, themes in Tamil script) to search the Tamil verses.\n\n"
                f"Query: {query}\n"
                "JSON:"
            )
            try:
                response = self.gemini_model.generate_content(
                    prompt,
                    request_options={"timeout": 15},
                )
                raw = response.text.strip()
                match = re.search(r"\{.*\}", raw, re.DOTALL)
                if match:
                    parsed = json.loads(match.group(0))
                    raw_intent = str(parsed.get("intent", "")).strip().lower()
                    intent = heuristic_intent
                    for possible in ["Both", "Silappatikaram", "Manimegalai"]:
                        if possible.lower() in raw_intent:
                            intent = possible
                            break
                    gemini_terms = [
                        str(t).strip()
                        for t in parsed.get("tamil_terms", [])
                        if isinstance(t, str) and t.strip()
                    ]
                    combined_terms = list(dict.fromkeys(gemini_terms + lexicon_terms))
                    expanded_query = f"{query} {' '.join(combined_terms)}".strip()
                    return intent, expanded_query, combined_terms
            except Exception as e:
                print(f"Gemini query analysis error: {e}")

        expanded_query = f"{query} {' '.join(lexicon_terms)}".strip()
        return heuristic_intent, expanded_query, lexicon_terms

    def detect_intent(self, query: str) -> str:
        intent, _, _ = self.analyze_query(query)
        return intent

    def hybrid_search(self, query: str, k: int = 15, intent: str = None, expanded_query: str = None, tamil_terms: list = None):
        if intent is None or expanded_query is None:
            det_intent, det_expanded, det_terms = self.analyze_query(query)
            if intent is None:
                intent = det_intent
            if expanded_query is None:
                expanded_query = det_expanded
            if tamil_terms is None:
                tamil_terms = det_terms
        tamil_terms = tamil_terms or []

        # Source-aware isolation mask
        if intent == "Silappatikaram":
            epic_mask = self.epic_lower == "silappatikaram"
        elif intent == "Manimegalai":
            epic_mask = self.epic_lower == "manimegalai"
        else:
            epic_mask = np.ones(len(self.chunks_df), dtype=bool)

        # Prefer substantive verses/commentary (>= 6 words) to avoid 1-word OCR headers
        substantive_mask = epic_mask & (self.word_counts >= 6)
        active_mask = substantive_mask if int(substantive_mask.sum()) >= k else epic_mask

        # 1. BM25 sparse word scoring
        query_tokens = self.tokenize_tamil(expanded_query)
        bm25_scores = self.bm25_index.get_scores(query_tokens) if query_tokens else np.zeros(len(self.chunks_df), dtype=np.float32)

        # 2. Char-ngram TF-IDF vector cosine scoring (captures Tamil inflections)
        query_vec = self.tfidf_vectorizer.transform([expanded_query]).astype(np.float32)
        tfidf_scores = (self.tfidf_matrix @ query_vec.T).toarray().ravel()

        masked_bm25 = np.where(active_mask, bm25_scores, -1e9)
        masked_tfidf = np.where(active_mask, tfidf_scores, -1e9)

        pool_n = min(max(k * 3, 30), int(active_mask.sum()))
        top_bm25_indices = np.argpartition(masked_bm25, -pool_n)[-pool_n:]
        top_bm25_indices = top_bm25_indices[np.argsort(masked_bm25[top_bm25_indices])[::-1]]

        top_tfidf_indices = np.argpartition(masked_tfidf, -pool_n)[-pool_n:]
        top_tfidf_indices = top_tfidf_indices[np.argsort(masked_tfidf[top_tfidf_indices])[::-1]]

        # 3. Reciprocal Rank Fusion (RRF)
        rrf_scores = {}
        for rank, idx in enumerate(top_tfidf_indices):
            if masked_tfidf[idx] > -1e8:
                rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (60 + rank)
        for rank, idx in enumerate(top_bm25_indices):
            if masked_bm25[idx] > -1e8:
                rrf_scores[int(idx)] = rrf_scores.get(int(idx), 0.0) + 1.0 / (60 + rank)

        candidate_indices = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)[:k]

        # Multi-signal lightweight reranking
        if not candidate_indices:
            return self.chunks_df.iloc[[]], np.array([])

        max_rrf = max(rrf_scores[i] for i in candidate_indices) or 1.0
        max_bm25 = max(float(bm25_scores[i]) for i in candidate_indices) or 1.0
        max_tfidf = max(float(tfidf_scores[i]) for i in candidate_indices) or 1.0
        tamil_terms_lower = [t.lower() for t in tamil_terms if len(t) > 1]

        reranked = []
        for idx in candidate_indices:
            norm_rrf = rrf_scores[idx] / max_rrf
            norm_bm25 = max(0.0, float(bm25_scores[idx])) / max_bm25
            norm_tfidf = max(0.0, float(tfidf_scores[idx])) / max_tfidf

            ent_str = self.entities_list[idx]
            ent_hits = 0
            if ent_str and ent_str != "none" and tamil_terms_lower:
                ent_hits = sum(1 for t in tamil_terms_lower if t in ent_str)
            ent_bonus = min(0.15, ent_hits * 0.05)

            wc = int(self.word_counts[idx])
            length_factor = min(wc, 60) / 60.0  # rewards fuller stanzas over tiny fragments

            score = (
                0.42 * norm_rrf
                + 0.28 * norm_tfidf
                + 0.15 * norm_bm25
                + 0.10 * length_factor
                + ent_bonus
            )
            reranked.append((idx, min(0.9999, round(float(score), 4))))

        reranked.sort(key=lambda x: x[1], reverse=True)
        top_5 = reranked[:5]
        top_indices = [item[0] for item in top_5]
        top_scores = [item[1] for item in top_5]

        result_df = self.chunks_df.iloc[top_indices].copy()
        result_df["rerank_score"] = top_scores
        return result_df

    def _extractive_answer(self, query, intent, best_results, unique_sources):
        """Synthesize an answer from retrieved passages when Gemini is unavailable."""
        passages = []
        for _, row in best_results.iterrows():
            book = self._format_epic(row.get("epic", "Epic"))
            chapter = row.get("verse_ref") or f"Kaathai {row.get('kaathai', 'Unknown')}"
            verse = re.sub(r"\s+", " ", str(row.get("text", ""))).strip()
            if len(verse) > 280:
                verse = verse[:277] + "..."
            passages.append(f"[{book} — {chapter}] {verse}")

        if intent == "Both":
            intent_note = (
                "This query spans both Silappatikaram and Manimegalai. "
                "The following passages draw across both epics.\n\n"
            )
        elif intent == "Silappatikaram":
            intent_note = "Retrieved exclusively from Silappatikaram sources.\n\n"
        else:
            intent_note = "Retrieved exclusively from Manimegalai sources.\n\n"

        answer_parts = [
            f'Based on the Twin Epics corpus ({len(self.chunks_df):,} chunks), here are the top retrieved passages for: "{query}"\n',
            intent_note,
        ]
        for i, passage in enumerate(passages, 1):
            answer_parts.append(f"{i}. {passage}\n")

        answer_parts.append(
            f"\nSources consulted: {', '.join(unique_sources)}.\n"
            "(Extractive synthesis — set GEMINI_API_KEY for full generative answers.)"
        )
        return "\n".join(answer_parts)

    def ask_tamil_pro_rag(self, query, k=15):
        t0 = time.time()
        intent, expanded_query, tamil_terms = self.analyze_query(query)

        best_results = self.hybrid_search(
            query,
            k=k,
            intent=intent,
            expanded_query=expanded_query,
            tamil_terms=tamil_terms,
        )

        context = ""
        sources = []
        retrieved_passages = []

        for _, row in best_results.iterrows():
            book = self._format_epic(row.get("epic", "Epic"))
            chapter = row.get("verse_ref") or f"{book} · Kaathai {row.get('kaathai', 'Unknown')}"
            verse = re.sub(r"\s+", " ", str(row.get("text", ""))).strip()
            score = float(row.get("rerank_score", 0.0))

            context += f"\nSOURCE: {book} ({chapter})\nVERSE: {verse}\n"
            sources.append(str(chapter))
            retrieved_passages.append({
                "epic": book,
                "chapter": str(chapter),
                "text": verse,
                "score": round(score, 4),
            })

        unique_sources = list(dict.fromkeys(sources))

        if self.gemini_configured and self.gemini_model and retrieved_passages:
            comparative_instruction = (
                "Since this query involves both epics, synthesize evidence from both "
                "Silappatikaram and Manimegalai, highlighting thematic connections and transitions."
                if intent == "Both"
                else f"Focus strictly on evidence from {intent}."
            )

            prompt = (
                "You are an expert scholar of the classical Tamil twin epics Silappatikaram and Manimegalai.\n"
                "Answer the scholarly question using the retrieved Tamil epic passages below and cite the chapter/stanza references.\n"
                f"{comparative_instruction}\n\n"
                f"RETRIEVED CONTEXT:\n{context}\n\n"
                f"QUESTION: {query}\n\n"
                "INSTRUCTIONS:\n"
                "- Provide a clear, well-structured, academic answer in the same language as the question (English or Tamil).\n"
                "- Ground your explanation in the retrieved Tamil passages and quote key Tamil terms/names where helpful.\n"
                "- Be concise, accurate, and cite the relevant Kaathai/Stanza references.\n"
            )
            try:
                answer = self.gemini_model.generate_content(
                    prompt,
                    request_options={"timeout": 25},
                ).text
            except Exception as e:
                print(f"Gemini generation error: {e}")
                answer = self._extractive_answer(query, intent, best_results, unique_sources)
        else:
            answer = self._extractive_answer(query, intent, best_results, unique_sources)

        elapsed = time.time() - t0
        return {
            "answer": answer,
            "sources": unique_sources,
            "intent": intent,
            "latency": round(elapsed, 2),
            "retrieved_passages": retrieved_passages,
            "generation_mode": "gemini" if self.gemini_configured else "extractive",
            "expanded_terms": tamil_terms[:8],
        }

    def get_stats(self):
        raw_counts = self.chunks_df["epic"].value_counts().to_dict()
        epic_counts = {}
        for key, count in raw_counts.items():
            formatted = self._format_epic(key)
            epic_counts[formatted] = epic_counts.get(formatted, 0) + int(count)

        return {
            "total_chunks": int(len(self.chunks_df)),
            "epic_breakdown": epic_counts,
            "dimension": self.dimension,
            "gemini_api_configured": self.gemini_configured,
            "data_dir": self.data_dir,
            "generation_mode": "gemini" if self.gemini_configured else "extractive",
            "search_mode": "BM25 + Char-TFIDF + RRF",
        }
