from __future__ import annotations

import re

from backend.app.config import settings
from backend.app.retrieval import SearchResult
from backend.app.schemas import Citation, Grounding


UNKNOWN_ANSWER = "I could not find enough information in the knowledge base to answer that."


def generate_answer(question: str, results: list[SearchResult]) -> tuple[str, list[Citation], Grounding]:
    if settings.generation_provider == "openai" and settings.openai_api_key:
        try:
            return _generate_with_openai(question, results)
        except Exception:
            pass
    return _generate_extractive(question, results)


def _generate_extractive(
    question: str, results: list[SearchResult]
) -> tuple[str, list[Citation], Grounding]:
    if not results or results[0].score < 0.08:
        return UNKNOWN_ANSWER, [], Grounding(
            status="unsupported",
            support_level="none",
            evidence_count=0,
        )

    question_terms = set(_content_tokens(question))
    sentences: list[tuple[float, int, SearchResult, str]] = []
    for result in results:
        for sentence in _sentences(result.chunk.text):
            sentence_terms = set(_content_tokens(sentence))
            overlap_count = len(question_terms & sentence_terms)
            lexical_overlap = overlap_count / max(len(question_terms), 1)
            score = result.score + lexical_overlap
            sentences.append((score, overlap_count, result, sentence))

    ranked_sentences = sorted(sentences, key=lambda item: item[0], reverse=True)
    best_overlap = 0
    if ranked_sentences:
        best_overlap = max(
            len(question_terms & set(_content_tokens(sentence)))
            for _, _, _, sentence in ranked_sentences[:3]
        )
    if best_overlap == 0:
        return UNKNOWN_ANSWER, [], Grounding(
            status="unsupported",
            support_level="none",
            evidence_count=0,
        )

    top_source = results[0].chunk.source
    top_sentences = [
        item
        for item in ranked_sentences
        if item[2].chunk.source == top_source or item[1] >= 2
    ][:3]
    answer = " ".join(sentence for _, _, _, sentence in top_sentences).strip()
    if not answer:
        answer = results[0].chunk.text

    cited_results = []
    seen_ids: set[str] = set()
    for _, _, result, _ in top_sentences:
        if result.chunk.chunk_id not in seen_ids:
            cited_results.append(result)
            seen_ids.add(result.chunk.chunk_id)

    citations = [
        Citation(
            source=result.chunk.source,
            section=result.chunk.section,
            chunk_id=result.chunk.chunk_id,
            text=result.chunk.text,
        )
        for result in cited_results
    ]
    support_level = "strong" if len(citations) >= 2 or results[0].score >= 0.2 else "medium"
    return answer, citations, Grounding(
        status="supported",
        support_level=support_level,
        evidence_count=len(citations),
    )


def _generate_with_openai(
    question: str, results: list[SearchResult]
) -> tuple[str, list[Citation], Grounding]:
    from openai import OpenAI

    context = "\n\n".join(
        f"[{index}] source={result.chunk.source} section={result.chunk.section}\n{result.chunk.text}"
        for index, result in enumerate(results, start=1)
    )
    prompt = (
        "You are a customer support assistant. Answer using only the context. "
        "If the context is insufficient, say you could not find enough information. "
        "Cite sources by filename and section.\n\n"
        f"Context:\n{context}\n\nQuestion: {question}"
    )
    client = OpenAI(api_key=settings.openai_api_key)
    response = client.responses.create(
        model=settings.openai_model,
        input=prompt,
    )
    answer = response.output_text.strip()
    citations = [
        Citation(
            source=result.chunk.source,
            section=result.chunk.section,
            chunk_id=result.chunk.chunk_id,
            text=result.chunk.text,
        )
        for result in results[:3]
    ]
    status = "unsupported" if "could not find enough information" in answer.lower() else "supported"
    return answer, citations if status == "supported" else [], Grounding(
        status=status,
        support_level="llm_generated",
        evidence_count=len(citations) if status == "supported" else 0,
    )


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[.!?])\s+", text) if part.strip()]


def _tokens(text: str) -> list[str]:
    return [_stem(token) for token in re.findall(r"[a-z0-9]+", text.lower())]


def _content_tokens(text: str) -> list[str]:
    return [
        token
        for token in _tokens(text)
        if token not in _STOPWORDS and token not in _GENERIC_SUPPORT_TERMS
    ]


def _stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 4 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s"):
        return token[:-1]
    return token


_STOPWORDS = {
    "a",
    "after",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "have",
    "how",
    "i",
    "if",
    "in",
    "is",
    "it",
    "me",
    "my",
    "of",
    "on",
    "or",
    "should",
    "the",
    "them",
    "through",
    "to",
    "what",
    "when",
    "where",
    "with",
    "you",
}

_GENERIC_SUPPORT_TERMS = {
    "business",
    "customer",
    "day",
    "delivery",
    "inventory",
    "item",
    "offer",
    "order",
    "package",
    "same",
    "support",
}
