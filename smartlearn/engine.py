import csv
import json
import re
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def load_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def load_resources(path):
    with open(path, newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        row["topics"] = [topic.strip() for topic in row["topics"].split("|") if topic.strip()]
    return rows


def clean_text(value):
    return re.sub(r"\s+", " ", str(value or "")).strip()


def split_sentences(text):
    return [
        part.strip()
        for part in re.split(r"(?<=[.!?])\s+", clean_text(text))
        if len(part.strip()) > 20
    ]


class HybridSearch:
    """Combines TF-IDF keyword ranking with dense-vector semantic ranking."""

    def __init__(self, records, model, text_builder):
        if not records:
            raise ValueError("The search collection is empty.")

        self.records = records
        self.model = model
        self.texts = [clean_text(text_builder(record)) for record in records]

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        self.tfidf_matrix = self.vectorizer.fit_transform(self.texts)

        vectors = self.model.encode(
            self.texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

        self.dimension = vectors.shape[1]
        self.faiss_index = faiss.IndexFlatIP(self.dimension)
        self.faiss_index.add(vectors)

    def search(self, query, top_k=5):
        query = clean_text(query)
        if not query:
            return []

        limit = min(len(self.records), max(top_k * 3, 10))

        query_vector = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

        semantic_scores, semantic_ids = self.faiss_index.search(query_vector, limit)
        semantic_rank = {
            int(record_id): rank
            for rank, record_id in enumerate(semantic_ids[0], start=1)
            if record_id >= 0
        }
        semantic_score_map = {
            int(record_id): float(score)
            for record_id, score in zip(semantic_ids[0], semantic_scores[0])
            if record_id >= 0
        }

        query_tfidf = self.vectorizer.transform([query])
        keyword_scores = cosine_similarity(query_tfidf, self.tfidf_matrix).ravel()
        keyword_order = np.argsort(keyword_scores)[::-1][:limit]
        keyword_rank = {
            int(record_id): rank
            for rank, record_id in enumerate(keyword_order, start=1)
        }

        candidate_ids = set(semantic_rank) | set(keyword_rank)
        ranked = []

        # Reciprocal Rank Fusion combines rankings without pretending that
        # TF-IDF and embedding scores are calibrated probabilities.
        for record_id in candidate_ids:
            sem_rank = semantic_rank.get(record_id)
            key_rank = keyword_rank.get(record_id)
            rrf_score = 0.0
            if sem_rank is not None:
                rrf_score += 1.0 / (60 + sem_rank)
            if key_rank is not None:
                rrf_score += 1.0 / (60 + key_rank)

            ranked.append({
                "record": self.records[record_id],
                "semantic_score": semantic_score_map.get(record_id, 0.0),
                "keyword_score": float(keyword_scores[record_id]),
                "rrf_score": rrf_score,
            })

        ranked.sort(key=lambda item: item["rrf_score"], reverse=True)
        return ranked[:top_k]


class SmartLearnEngine:
    # Starting thresholds only. They must be validated against labelled queries.
    # Similarity values are not probabilities.
    MIN_SEMANTIC_SCORE = 0.32
    MIN_KEYWORD_SCORE = 0.06

    def __init__(self, resources, knowledge, model):
        self.resources = resources
        self.knowledge = knowledge
        self.model = model

        self.resource_search = HybridSearch(
            resources,
            model,
            lambda item: " ".join([
                item["title"], item["description"], item["level"],
                item["type"], " ".join(item["topics"])
            ]),
        )
        self.knowledge_search = HybridSearch(
            knowledge,
            model,
            lambda item: item["title"] + " " + item["content"],
        )

    def recommend(self, query, level="Any level", resource_type="Any type", top_k=5):
        results = self.resource_search.search(query, top_k=min(len(self.resources), 15))
        selected = []

        for result in results:
            item = result["record"]
            if level != "Any level" and item["level"].lower() != level.lower():
                continue
            if resource_type != "Any type" and item["type"].lower() != resource_type.lower():
                continue

            # The app uses rank fusion for ordering and separate similarity
            # signals for a conservative minimum-match check.
            if (
                result["semantic_score"] < self.MIN_SEMANTIC_SCORE
                and result["keyword_score"] < self.MIN_KEYWORD_SCORE
            ):
                continue

            selected.append({
                **item,
                "semantic_score": result["semantic_score"],
                "keyword_score": result["keyword_score"],
            })
            if len(selected) >= top_k:
                break

        return selected

    def retrieve(self, query, top_k=3):
        return self.knowledge_search.search(query, top_k=top_k)

    def answer_from_evidence(self, query, top_k=3, max_sentences=3):
        results = self.retrieve(query, top_k=top_k)
        if not results:
            return {
                "supported": False,
                "message": "I couldn't find a useful match in the notes available to this app. Try a different or more specific question.",
                "sentences": [],
                "sources": [],
                "retrieval_score": 0.0,
            }

        best = results[0]
        has_enough_match = (
            best["semantic_score"] >= self.MIN_SEMANTIC_SCORE
            or best["keyword_score"] >= self.MIN_KEYWORD_SCORE
        )

        if not has_enough_match:
            return {
                "supported": False,
                "message": "I couldn't find enough relevant information in the notes, so I won't guess. Try a question about one of the topics listed in the app.",
                "sentences": [],
                "sources": [],
                "retrieval_score": best["semantic_score"],
            }

        # Select original sentences from retrieved documents. No LLM writes
        # new factual claims in this version.
        candidate_sentences = []
        source_by_id = {}

        for result in results:
            record = result["record"]
            source_by_id[record["id"]] = {
                "title": record["title"],
                "url": record["url"],
            }
            sentences = split_sentences(record["content"])
            if not sentences:
                continue

            sentence_vectors = self.model.encode(
                sentences,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype("float32")
            query_vector = self.model.encode(
                [query],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            ).astype("float32")[0]

            semantic_sentence_scores = sentence_vectors @ query_vector
            sentence_tfidf = self.knowledge_search.vectorizer.transform(sentences)
            query_tfidf = self.knowledge_search.vectorizer.transform([query])
            lexical_sentence_scores = cosine_similarity(query_tfidf, sentence_tfidf).ravel()

            for sentence, semantic_score, lexical_score in zip(
                sentences, semantic_sentence_scores, lexical_sentence_scores
            ):
                candidate_sentences.append({
                    "text": sentence,
                    "score": 0.7 * float(semantic_score) + 0.3 * float(lexical_score),
                    "source_id": record["id"],
                })

        candidate_sentences.sort(key=lambda item: item["score"], reverse=True)

        chosen = []
        seen = set()
        used_sources = []
        for item in candidate_sentences:
            normalized = item["text"].lower()
            if normalized in seen:
                continue
            seen.add(normalized)
            chosen.append(item["text"])
            source_id = item["source_id"]
            if source_id not in used_sources:
                used_sources.append(source_id)
            if len(chosen) >= max_sentences:
                break

        sources = [source_by_id[source_id] for source_id in used_sources]
        return {
            "supported": bool(chosen),
            "message": "" if chosen else "I found related notes, but couldn't select a useful supporting passage.",
            "sentences": chosen,
            "sources": sources,
            "retrieval_score": best["semantic_score"],
        }
