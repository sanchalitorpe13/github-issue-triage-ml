"""
Issue Similarity & Duplicate Discovery Engine.
Uses TF-IDF vectorization and cosine similarity to discover related issues and
potential duplicate reports across titles and bodies.
"""
from typing import Any, Dict, List, Set, Union
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from src.triage_ml.analytics.schema import SimilarIssuePair


def discover_similar_issues(
    items: List[Dict[str, Any]],
    similarity_threshold: float = 0.30,
    max_pairs: int = 15
) -> List[SimilarIssuePair]:
    """
    Computes pairwise textual similarity across issues to discover potential duplicates.

    Args:
        items: List of issues or paired triage items.
        similarity_threshold: Minimum cosine similarity score (0.0 - 1.0) to report (default: 0.30).
        max_pairs: Maximum number of highest-scoring pairs to return.

    Returns:
        List[SimilarIssuePair]: Discovered similar pairs sorted by similarity score.
    """
    if len(items) < 2:
        return []

    # 1. Prepare text documents and issue metadata
    docs: List[str] = []
    meta: List[Dict[str, Any]] = []

    for item in items:
        if "github_issue" in item and "triage_result" in item:
            gh = item.get("github_issue") or {}
            tr = item.get("triage_result") or {}
        else:
            tr = item
            gh = item.get("metadata", {}) or item

        issue_id = gh.get("number") or gh.get("id") or tr.get("issue_id", "unknown")
        title = str(gh.get("title") or tr.get("title") or "").strip()
        body = str(gh.get("body") or "").strip()

        # Weight title by repeating it
        doc_text = f"{title} {title} {body}"
        docs.append(doc_text)
        meta.append({"id": issue_id, "title": title})

    # 2. Fit TF-IDF on corpus
    try:
        vectorizer = TfidfVectorizer(
            max_features=2500,
            ngram_range=(1, 1),
            stop_words="english",
            sublinear_tf=True
        )
        tfidf_matrix = vectorizer.fit_transform(docs)
    except Exception:
        return []

    # 3. Compute Cosine Similarity Matrix
    sim_matrix = cosine_similarity(tfidf_matrix, tfidf_matrix)
    feature_names = vectorizer.get_feature_names_out()

    pairs: List[SimilarIssuePair] = []
    n = len(items)

    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim_matrix[i, j])
            if score >= similarity_threshold:
                # Find top shared non-zero terms
                vec_i = tfidf_matrix[i].toarray()[0]
                vec_j = tfidf_matrix[j].toarray()[0]
                shared_weights = vec_i * vec_j
                top_indices = np.argsort(shared_weights)[::-1][:4]
                shared_terms = [
                    feature_names[idx]
                    for idx in top_indices
                    if shared_weights[idx] > 0
                ]

                match_type = "Potential Duplicate" if score >= 0.50 else "Related Issue"

                pairs.append(SimilarIssuePair(
                    issue_a_id=meta[i]["id"],
                    issue_a_title=meta[i]["title"],
                    issue_b_id=meta[j]["id"],
                    issue_b_title=meta[j]["title"],
                    similarity_score=round(score, 3),
                    match_type=match_type,
                    shared_terms=shared_terms
                ))

    # Sort descending by similarity score and truncate
    pairs.sort(key=lambda p: p.similarity_score, reverse=True)
    return pairs[:max_pairs]
