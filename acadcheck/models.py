"""Domain models shared by detection, persistence, reporting and the UI."""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import asdict, dataclass, field, fields
from typing import Any

from .textnorm import NormalizedText, Sentence, Token, normalize, split_sentences

MATCH_EXACT = "exact_phrase"
MATCH_TFIDF = "tfidf"
MATCH_SEMANTIC = "semantic"

MATCH_TYPE_LABELS = {
    MATCH_EXACT: "Exact phrase",
    MATCH_TFIDF: "Word overlap (TF-IDF)",
    MATCH_SEMANTIC: "Semantic (meaning)",
}

MATCH_TYPE_ORDER = {MATCH_EXACT: 3, MATCH_TFIDF: 2, MATCH_SEMANTIC: 1}

# ----------------------------------------------------------------------
# Source credibility categories
# ----------------------------------------------------------------------
SOURCE_PEER_REVIEWED = "peer_reviewed"
SOURCE_REPOSITORY = "repository"
SOURCE_UNIVERSITY = "university"
SOURCE_GOVERNMENT = "government"
SOURCE_EDUCATION = "education"
SOURCE_GENERAL = "general"

SOURCE_CATEGORY_LABELS = {
    SOURCE_PEER_REVIEWED: "Peer-reviewed publication",
    SOURCE_REPOSITORY: "Research repository",
    SOURCE_UNIVERSITY: "University / institutional site",
    SOURCE_GOVERNMENT: "Government site",
    SOURCE_EDUCATION: "Educational publication",
    SOURCE_GENERAL: "General web / blog",
}

# Lower rank = more academically credible; used to order results.
SOURCE_CATEGORY_ORDER = {
    SOURCE_PEER_REVIEWED: 0,
    SOURCE_REPOSITORY: 1,
    SOURCE_UNIVERSITY: 2,
    SOURCE_GOVERNMENT: 3,
    SOURCE_EDUCATION: 4,
    SOURCE_GENERAL: 5,
}


def category_label(key: str) -> str:
    return SOURCE_CATEGORY_LABELS.get(key, "Unclassified source")


def _known_fields(cls: type, item: dict[str, Any]) -> dict[str, Any]:
    """Drop keys a saved report still carries but this version no longer has."""
    names = {field_info.name for field_info in fields(cls)}
    return {key: value for key, value in item.items() if key in names}


@dataclass
class Document:
    """A normalized document: submission, corpus source or fetched web page."""

    id: str
    title: str
    raw: str
    norm: NormalizedText
    sentences: tuple[Sentence, ...]
    tokens: tuple[Token, ...]
    word_count: int
    author: str = ""
    year: str = ""
    filename: str = ""
    token_starts: tuple[int, ...] = ()
    # Online provenance (empty for local documents).
    url: str = ""
    provider: str = ""
    category: str = ""
    publication_date: str = ""
    retrieved_at: str = ""

    @classmethod
    def from_text(
        cls,
        doc_id: str,
        title: str,
        raw: str,
        author: str = "",
        year: str = "",
        filename: str = "",
        *,
        url: str = "",
        provider: str = "",
        category: str = "",
        publication_date: str = "",
        retrieved_at: str = "",
    ) -> "Document":
        norm = normalize(raw)
        sentences = split_sentences(norm.text)
        tokens = tuple(token for sentence in sentences for token in sentence.tokens)
        return cls(
            id=doc_id,
            title=title,
            raw=raw,
            norm=norm,
            sentences=sentences,
            tokens=tokens,
            word_count=len(tokens),
            author=author,
            year=year,
            filename=filename,
            token_starts=tuple(token.start for token in tokens),
            url=url,
            provider=provider,
            category=category,
            publication_date=publication_date,
            retrieved_at=retrieved_at,
        )

    @property
    def is_online(self) -> bool:
        return bool(self.url)

    @property
    def citation(self) -> str:
        parts = [self.author] if self.author else []
        if self.year:
            parts.append(f"({self.year})")
        return " ".join(parts) if parts else "Unattributed source"

    def raw_slice(self, char_start: int, char_end: int) -> str:
        return self.norm.raw_slice(char_start, char_end)

    def line_number(self, char_offset: int) -> int:
        return self.norm.line_number(char_offset)

    def word_range(self, char_start: int, char_end: int) -> tuple[int, int]:
        """Inclusive-start/exclusive-end word indices covered by a char span."""
        starts = self.token_starts
        low = bisect_left(starts, char_start)
        high = bisect_left(starts, char_end)
        return low, max(low, high)


@dataclass
class MatchedPassage:
    """One piece of evidence: submission text matched to a source passage."""

    index: int
    match_type: str
    confidence: float
    submission_text: str
    submission_char_start: int
    submission_char_end: int
    submission_line: int
    source_id: str
    source_title: str
    source_citation: str
    source_text: str
    source_char_start: int
    source_char_end: int
    source_line: int
    note: str
    # Online provenance.
    source_url: str = ""
    source_category: str = ""
    source_publication_date: str = ""
    source_retrieved_at: str = ""

    @property
    def type_label(self) -> str:
        return MATCH_TYPE_LABELS.get(self.match_type, self.match_type)

    @property
    def category_label(self) -> str:
        return category_label(self.source_category) if self.source_category else ""

    @property
    def word_count(self) -> int:
        from .textnorm import count_words

        return count_words(self.submission_text)


@dataclass
class SourceSummary:
    source_id: str
    title: str
    citation: str
    matched_words: int
    matched_percentage: float
    document_similarity: float
    passages: int
    # Online provenance.
    url: str = ""
    category: str = ""
    provider: str = ""
    publication_date: str = ""
    retrieved_at: str = ""

    @property
    def category_label(self) -> str:
        return category_label(self.category) if self.category else ""


@dataclass
class DiscoveredSource:
    """A candidate returned by a provider that was not read as full text.

    Only the metadata needed to list the candidate as an unread lead is kept;
    a candidate never carries matching evidence.
    """

    title: str
    url: str
    provider: str = ""
    note: str = ""
    category: str = ""


@dataclass
class ProviderRunStats:
    """What one provider returned, and how often it failed, in one check."""

    provider: str
    label: str
    queries: int = 0
    results: int = 0
    failures: int = 0
    error: str = ""


@dataclass
class OnlineSearchReport:
    """What the online discovery stage did, independent of the matchers."""

    status: str = "not requested for this check"
    providers: list[str] = field(default_factory=list)
    queries: list[str] = field(default_factory=list)
    discovered: list[DiscoveredSource] = field(default_factory=list)
    discovered_count: int = 0
    fetched_count: int = 0
    provider_stats: list[ProviderRunStats] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


@dataclass
class AnalysisResult:
    submission_title: str
    word_count: int
    analyzable_word_chars: int
    matched_word_chars: int
    matched_percentage: float
    matched_words: int
    sources: list[SourceSummary]
    passages: list[MatchedPassage]
    discovered: list[DiscoveredSource]
    semantic_status: str
    discovery_status: str
    corpus_size: int
    thresholds: dict[str, Any]
    warnings: list[str]
    created_at: str
    elapsed_seconds: float
    # Per-detector breakdown and online coverage.
    match_percentages: dict[str, float] = field(default_factory=dict)
    online_discovered: int = 0
    online_fetched: int = 0
    online_verified: int = 0
    providers: list[str] = field(default_factory=list)
    search_queries: list[str] = field(default_factory=list)
    provider_stats: list[ProviderRunStats] = field(default_factory=list)

    # -- serialization -------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": 2,
            "submission_title": self.submission_title,
            "word_count": self.word_count,
            "analyzable_word_chars": self.analyzable_word_chars,
            "matched_word_chars": self.matched_word_chars,
            "matched_percentage": self.matched_percentage,
            "matched_words": self.matched_words,
            "sources": [asdict(source) for source in self.sources],
            "passages": [asdict(passage) for passage in self.passages],
            "discovered": [asdict(item) for item in self.discovered],
            "semantic_status": self.semantic_status,
            "discovery_status": self.discovery_status,
            "corpus_size": self.corpus_size,
            "thresholds": dict(self.thresholds),
            "warnings": list(self.warnings),
            "created_at": self.created_at,
            "elapsed_seconds": self.elapsed_seconds,
            "match_percentages": dict(self.match_percentages),
            "online_discovered": self.online_discovered,
            "online_fetched": self.online_fetched,
            "online_verified": self.online_verified,
            "providers": list(self.providers),
            "search_queries": list(self.search_queries),
            "provider_stats": [asdict(item) for item in self.provider_stats],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AnalysisResult":
        return cls(
            submission_title=data.get("submission_title", "Untitled"),
            word_count=int(data.get("word_count", 0)),
            analyzable_word_chars=int(data.get("analyzable_word_chars", 0)),
            matched_word_chars=int(data.get("matched_word_chars", 0)),
            matched_percentage=float(data.get("matched_percentage", 0.0)),
            matched_words=int(data.get("matched_words", 0)),
            sources=[
                SourceSummary(**_known_fields(SourceSummary, item))
                for item in data.get("sources", [])
            ],
            passages=[
                MatchedPassage(**_known_fields(MatchedPassage, item))
                for item in data.get("passages", [])
            ],
            discovered=[
                DiscoveredSource(**_known_fields(DiscoveredSource, item))
                for item in data.get("discovered", [])
            ],
            semantic_status=data.get("semantic_status", "not run"),
            discovery_status=data.get("discovery_status", "not requested"),
            corpus_size=int(data.get("corpus_size", 0)),
            thresholds=dict(data.get("thresholds", {})),
            warnings=list(data.get("warnings", [])),
            created_at=data.get("created_at", ""),
            elapsed_seconds=float(data.get("elapsed_seconds", 0.0)),
            match_percentages={
                key: float(value)
                for key, value in (data.get("match_percentages") or {}).items()
            },
            online_discovered=int(data.get("online_discovered", 0)),
            online_fetched=int(data.get("online_fetched", 0)),
            online_verified=int(data.get("online_verified", 0)),
            providers=list(data.get("providers", [])),
            search_queries=list(data.get("search_queries", [])),
            provider_stats=[
                ProviderRunStats(**item) for item in data.get("provider_stats", [])
            ],
        )
