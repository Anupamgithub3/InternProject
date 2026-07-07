"""
rag_engine.py — Core RAG logic for Fake News Detection.

Architecture:
  1. Embed user article with sentence-transformers (all-MiniLM-L6-v2)
  2. Semantic search in local ChromaDB (labeled_csvs + news_cache)
  3. LIVE NewsAPI search for current real-world articles
  4. Build a structured prompt with ALL retrieved evidence
  5. Gemini synthesizes the final verdict

The ML classifier (TF-IDF + LogisticRegression) remains separate — it judges
writing style. The RAG layer judges factual content using retrieved evidence
from BOTH the local vector store AND live news API.
"""

import os
import re
import hashlib
import time
import threading
from collections import Counter
from typing import List, Dict, Tuple, Optional

import requests
import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer
from google import genai
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Paths & Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

# Load environment
load_dotenv(os.path.join(BASE_DIR, ".env"))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
NEWS_API_KEY = os.getenv("NEWS_API_KEY")

# ---------------------------------------------------------------------------
# Lazy-loaded singletons (loaded once, reused across requests)
# ---------------------------------------------------------------------------
_embedding_model: Optional[SentenceTransformer] = None
_chroma_client: Optional[chromadb.PersistentClient] = None
_collection: Optional[chromadb.Collection] = None
_init_lock = threading.Lock()


def _get_embedding_model() -> SentenceTransformer:
    """Return the singleton embedding model."""
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


def _get_chroma_collection() -> Optional[chromadb.Collection]:
    """Return the singleton ChromaDB collection (None if not yet built)."""
    global _chroma_client, _collection
    if _collection is not None:
        return _collection

    with _init_lock:
        if _collection is not None:
            return _collection

        if not os.path.exists(CHROMA_PATH):
            return None  # Vector store hasn't been built yet

        try:
            _chroma_client = chromadb.PersistentClient(
                path=CHROMA_PATH,
                settings=ChromaSettings(anonymized_telemetry=False),
            )
            _collection = _chroma_client.get_or_create_collection(
                name="news_articles",
                metadata={"hnsw:space": "cosine"},
            )
        except Exception:
            return None

    return _collection


def is_vector_store_ready() -> bool:
    """Check if the ChromaDB vector store exists and has data."""
    col = _get_chroma_collection()
    if col is None:
        return False
    try:
        return col.count() > 0
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Embedding helper
# ---------------------------------------------------------------------------

def embed_texts(texts: List[str]) -> List[List[float]]:
    """Embed a list of text strings into dense vectors."""
    model = _get_embedding_model()
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return embeddings.tolist()


# ---------------------------------------------------------------------------
# Semantic Search
# ---------------------------------------------------------------------------

def semantic_search(
    query: str,
    top_k: int = 5,
    score_threshold: float = 0.3,
) -> List[Dict]:
    """
    Search the ChromaDB collection for articles semantically similar to `query`.

    Returns a list of dicts with keys:
        - text: str
        - label: "FAKE" | "TRUE" | "NEWS_CACHE"
        - score: float  (cosine distance, lower = more similar)
        - source: str   ("labeled_csv" | "news_cache")
    """
    col = _get_chroma_collection()
    if col is None:
        return []

    query_embedding = embed_texts([query])[0]

    try:
        results = col.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k * 2, col.count()),  # fetch extra for filtering
            include=["documents", "metadatas", "distances"],
        )
    except Exception:
        return []

    if not results or not results.get("ids") or not results["ids"][0]:
        return []

    hits = []
    for i, doc_id in enumerate(results["ids"][0]):
        distance = results["distances"][0][i]
        # Convert cosine distance to similarity score (1 - distance)
        similarity = 1.0 - distance

        if similarity < score_threshold:
            continue

        metadata = results["metadatas"][0][i] if results.get("metadatas") else {}
        document = results["documents"][0][i] if results.get("documents") else ""

        hits.append(
            {
                "text": document,
                "label": metadata.get("label", "UNKNOWN"),
                "score": round(similarity, 4),
                "source": metadata.get("source", "unknown"),
                "title": metadata.get("title", ""),
                "id": doc_id,
            }
        )

    # Sort by similarity descending, take top_k
    hits.sort(key=lambda x: x["score"], reverse=True)
    return hits[:top_k]


# ---------------------------------------------------------------------------
# Live NewsAPI Search (on-demand)
# ---------------------------------------------------------------------------

# Common English stopwords to filter out of keyword extraction
_KEYWORD_STOPWORDS = {
    "this", "that", "with", "from", "they", "have", "been", "were",
    "their", "about", "which", "after", "there", "would", "could",
    "should", "other", "these", "those", "being", "also", "will",
    "when", "where", "what", "into", "over", "some", "more", "only",
    "very", "just", "than", "then", "them", "like", "said", "year",
}


def extract_keywords(article: str, max_keywords: int = 6) -> Optional[str]:
    """
    Extract key search terms from the article for NewsAPI query.

    Uses word-frequency analysis on words 4+ characters long,
    excluding common stopwords. Returns an OR-joined query string
    or None if no meaningful keywords found.
    """
    words = re.findall(r"\b[a-zA-Z]{4,}\b", article.lower())
    filtered = [w for w in words if w not in _KEYWORD_STOPWORDS]

    if not filtered:
        return None

    word_freq = Counter(filtered)
    # Prefer longer words (more specific) among the top candidates
    candidates = word_freq.most_common(max_keywords * 3)
    candidates.sort(key=lambda x: (x[1], len(x[0])), reverse=True)
    top_words = [w for w, _ in candidates[:max_keywords]]

    if not top_words:
        return None

    # Use OR for broader coverage; wrap multi-word phrases not needed here
    return " OR ".join(top_words)


def _extract_search_phrases(article: str, max_phrases: int = 4) -> List[str]:
    """
    Extract specific, searchable phrases from the article for exact
    matching against NewsAPI. This targets the actual story rather
    than generic topic keywords.

    Strategy:
      1. First 6-10 words of the article (usually the lede/hook)
      2. Capitalized multi-word sequences (likely named entities)
    Returns up to max_phrases unique phrases, longest first.
    """
    phrases: List[str] = []

    # --- Strategy 1: First sentence / lede (most likely contains the story) ---
    sentences = re.split(r"[.!?]\s+", article.strip())
    if sentences:
        first_sent = sentences[0].strip()
        words = first_sent.split()
        # Use first 8-12 words as a search phrase
        if len(words) >= 5:
            phrases.append(" ".join(words[:10]))

    # --- Strategy 2: Capitalized multi-word sequences (named entities) ---
    # Match sequences of 2+ consecutive capitalized words
    cap_matches = re.findall(
        r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,})\b", article
    )
    for phrase in cap_matches:
        word_count = len(phrase.split())
        if 2 <= word_count <= 6:
            phrases.append(phrase)

    # --- Strategy 3: 4-6 word sliding windows from the first two sentences ---
    leading_text = " ".join(sentences[:2]) if len(sentences) >= 2 else sentences[0]
    leading_words = leading_text.split()
    for i in range(0, min(len(leading_words) - 3, 6)):
        window = " ".join(leading_words[i : i + 5])
        if len(window.split()) >= 4:
            phrases.append(window)

    # Deduplicate (case-insensitive), keep longest first for better specificity
    seen: set = set()
    unique: List[str] = []
    for p in sorted(phrases, key=lambda x: len(x), reverse=True):
        p_lower = p.lower()
        if p_lower not in seen and len(p_lower) > 15:
            seen.add(p_lower)
            unique.append(p)

    return unique[:max_phrases]


def _do_newsapi_query(query: str, max_results: int) -> List[Dict]:
    """Execute a single NewsAPI /v2/everything query and return hit dicts."""
    try:
        url = (
            "https://newsapi.org/v2/everything"
            f"?q={requests.utils.quote(query)}"
            "&language=en"
            "&sortBy=relevancy"
            f"&pageSize={max_results}"
            f"&apiKey={NEWS_API_KEY}"
        )
        resp = requests.get(url, timeout=10)
        data = resp.json()

        if data.get("status") != "ok":
            return []

        live_hits = []
        for a in data.get("articles", []):
            title = a.get("title", "")
            description = a.get("description") or ""
            content = a.get("content") or ""
            source_name = a.get("source", {}).get("name", "Unknown")
            article_url = a.get("url", "")
            published = a.get("publishedAt", "")

            combined = f"{title}. {description}. {content}"[:800]
            if not combined.strip():
                continue

            live_hits.append(
                {
                    "text": combined,
                    "title": title,
                    "label": "LIVE_NEWS",
                    "score": 1.0,
                    "source": "newsapi_live",
                    "url": article_url,
                    "source_name": source_name,
                    "published_at": published,
                }
            )
        return live_hits

    except Exception:
        return []


def search_live_news(article: str, max_results: int = 6) -> List[Dict]:
    """
    Two-phase search against NewsAPI /v2/everything:

    Phase 1 — EXACT PHRASE SEARCH:
      Extracts named entities and key phrases from the article and
      searches each as an exact-quoted phrase. This finds articles
      about the SAME story, not just the same topic.

    Phase 2 — KEYWORD FALLBACK:
      If phrase search returns fewer than 3 results, falls back to
      the broader OR-keyword search as a safety net.

    Returns deduplicated results (by URL), capped at max_results.
    """
    if not NEWS_API_KEY:
        return []

    all_hits: List[Dict] = []

    # ---- Phase 1: Exact phrase search ----
    phrases = _extract_search_phrases(article)
    for phrase in phrases:
        if len(all_hits) >= max_results:
            break
        # Quote the phrase for exact matching
        hits = _do_newsapi_query(f'"{phrase}"', max_results=3)
        all_hits.extend(hits)

    # ---- Phase 2: Keyword fallback ----
    if len(all_hits) < 4:
        keywords = extract_keywords(article)
        if keywords:
            hits = _do_newsapi_query(keywords, max_results=4)
            all_hits.extend(hits)

    # ---- Deduplicate by URL ----
    seen_urls: set = set()
    unique_hits: List[Dict] = []
    for hit in all_hits:
        url = hit.get("url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            unique_hits.append(hit)

    return unique_hits[:max_results]


# ---------------------------------------------------------------------------
# Gemini prompt builder & caller
# ---------------------------------------------------------------------------

def _parse_rag_verdict(gemini_response: str) -> str:
    """
    Extract the structured verdict label from Gemini's response.

    Expected format: "VERDICT: TRUE / FAKE / UNVERIFIED" on the first line.
    Falls back to scanning the full response for keywords if the format
    isn't followed exactly.
    """
    first_line = gemini_response.strip().split("\n")[0] if gemini_response else ""

    # Try structured format first
    match = re.match(
        r"^(?:VERDICT|FINAL VERDICT|RAG VERDICT)\s*:\s*(TRUE|FAKE|UNVERIFIED)",
        first_line,
        re.IGNORECASE,
    )
    if match:
        return match.group(1).upper()

    # Fallback: scan entire response for keywords
    upper = gemini_response.upper()
    if "UNVERIFIED" in upper:
        return "UNVERIFIED"
    if "VERDICT: TRUE" in upper or "VERDICT: TRUE" in upper:
        return "TRUE"
    if "VERDICT: FAKE" in upper or "VERDICT: FAKE" in upper:
        return "FAKE"

    # Last resort: word boundary match
    if re.search(r"\bUNVERIFIED\b", upper):
        return "UNVERIFIED"
    if re.search(r"\bTRUE\b", upper):
        return "TRUE"
    if re.search(r"\bFAKE\b", upper):
        return "FAKE"

    return "UNVERIFIED"  # default when unclear


def _build_rag_prompt(
    user_article: str,
    ml_prediction: str,
    retrieved_hits: List[Dict],
    live_news_hits: Optional[List[Dict]] = None,
) -> str:
    """Build a structured prompt for Gemini that includes ALL retrieved evidence."""

    # Separate ChromaDB sources
    pattern_matches = [h for h in retrieved_hits if h["source"] == "labeled_csv"]
    news_cache = [h for h in retrieved_hits if h["source"] == "news_cache"]

    evidence_block = ""

    # --- Live NewsAPI results (PRIMARY — real-world verification) ---
    if live_news_hits:
        evidence_block += "\n--- LIVE NEWS API RESULTS (Real-time web search) ---\n"
        evidence_block += "These are CURRENT articles found on the web matching your topic. Use these as the PRIMARY evidence for fact-checking.\n"
        for i, hit in enumerate(live_news_hits, 1):
            evidence_block += (
                f"\n[LIVE-{i}] SOURCE: {hit.get('source_name', 'Unknown')}"
                f" | Published: {hit.get('published_at', 'N/A')}\n"
                f"TITLE: {hit.get('title', 'N/A')}\n"
                f"URL: {hit.get('url', 'N/A')}\n"
                f"TEXT: {hit['text'][:500]}...\n"
            )

    # --- Local database: pattern matches (SECONDARY) ---
    if pattern_matches:
        evidence_block += "\n--- LOCAL DATABASE — Narrative Pattern Matches ---\n"
        evidence_block += "Similar articles from our labeled training dataset. Use these to detect known fake-news writing patterns.\n"
        for i, hit in enumerate(pattern_matches, 1):
            evidence_block += (
                f"\n[DB-{i}] LABEL: {hit['label']} | Similarity: {hit['score']}\n"
                f"TEXT: {hit['text'][:400]}...\n"
            )

    # --- Local database: cached news ---
    if news_cache:
        evidence_block += "\n--- CACHED NEWS (Periodic refresh) ---\n"
        for i, hit in enumerate(news_cache, 1):
            evidence_block += (
                f"\n[CACHE-{i}] TITLE: {hit.get('title', 'N/A')}"
                f" | Similarity: {hit['score']}\n"
                f"TEXT: {hit['text'][:400]}...\n"
            )

    prompt = f"""You are a senior fact-checking editor for a news verification platform.

A user submitted the following article for verification:

--- USER ARTICLE ---
{user_article[:2000]}
--- END ARTICLE ---

Our Machine Learning model analyzed the *writing style* of this article and classified it as: **{ml_prediction}**.

{evidence_block if evidence_block else "NO EVIDENCE FOUND — no similar articles in database and no live news results."}

YOUR TASK:
1. **Primary evidence**: If LIVE NEWS API RESULTS are present above, use those to fact-check. These are real articles from the web matching the user's topic.
2. Compare the user's article against live news: do the facts (names, events, dates, quotes) match reporting from legitimate news sources?
3. The local database (pattern matches) is SECONDARY — use it only to detect known fake-news writing patterns.
4. If the ML model's style-based prediction ({ml_prediction}) disagrees with your factual assessment, explain why — e.g., "The writing style appears legitimate, but the facts contradict verified sources" or "The ML flagged it on style alone, but live sources confirm the facts."

VERDICT RULES — you MUST classify into exactly ONE of these three categories:

- **TRUE**: Live news sources confirm the core facts (who, what, when, where). The key claims are corroborated by reputable outlets.
- **FAKE**: Live news sources contradict the article, OR the claims are demonstrably false, OR the article fabricates events that never occurred.
- **UNVERIFIED**: Use this when:
   * Live news results exist but do NOT directly confirm or deny the specific claims (e.g., related topic but different event).
   * The story appears to be breaking/developing and legitimate sources haven't reported on it yet.
   * Evidence is mixed, inconclusive, or insufficient to make a confident TRUE/FAKE call.
   * You find the event plausible but cannot verify key details (location, names, dates) from live sources.

CRITICAL: Do NOT call something FAKE just because a minor detail (like location) is missing from live sources. If the core event is plausible and partially corroborated, use UNVERIFIED. Only use FAKE when evidence actively contradicts the article.

YOUR RESPONSE FORMAT:
First line MUST be exactly: VERDICT: TRUE / FAKE / UNVERIFIED
Then provide 3-5 clear, concise sentences explaining your reasoning.

IMPORTANT: Never fabricate evidence. If you are uncertain, say so honestly."""

    return prompt


# Gemini response cache (simple in-memory TTL cache)
_gemini_cache: Dict[str, Tuple[str, float]] = {}
GEMINI_CACHE_TTL = 300  # 5 minutes


def call_gemini(prompt: str, model: str = "gemini-2.5-flash") -> str:
    """
    Call Gemini with caching. Returns the generated text or an error message.
    """
    if not GEMINI_API_KEY:
        return "Gemini API key not configured. Set GEMINI_API_KEY in .env"

    # Check cache
    cache_key = hashlib.md5(prompt.encode()).hexdigest()
    if cache_key in _gemini_cache:
        cached_response, cached_time = _gemini_cache[cache_key]
        if time.time() - cached_time < GEMINI_CACHE_TTL:
            return cached_response

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(model=model, contents=prompt)
        result = response.text

        # Store in cache
        _gemini_cache[cache_key] = (result, time.time())
        return result

    except Exception as e:
        return f"RAG verification temporarily unavailable. Error: {str(e)}"


# ---------------------------------------------------------------------------
# Main RAG pipeline (called from views)
# ---------------------------------------------------------------------------

def run_rag_pipeline(user_article: str, ml_prediction: str) -> Dict:
    """
    Full RAG pipeline:
      1. Semantic search in ChromaDB (local vector store)
      2. LIVE NewsAPI search for current real-world articles
      3. Build prompt with ALL retrieved evidence
      4. Call Gemini for synthesis

    Returns a dict with:
      - rag_verdict: str           (Gemini's explanation)
      - retrieved_articles: list   (ChromaDB evidence for the frontend)
      - live_news_articles: list   (NewsAPI results for the frontend)
      - vector_store_used: bool    (whether local ChromaDB was available)
      - live_search_used: bool     (whether NewsAPI was called successfully)
    """
    # ---- Step 1: ChromaDB semantic search ----
    vector_ready = is_vector_store_ready()

    if vector_ready:
        retrieved = semantic_search(user_article, top_k=5)
    else:
        retrieved = []

    # ---- Step 2: LIVE NewsAPI search ----
    live_news = search_live_news(user_article, max_results=6)
    live_search_used = bool(live_news)

    # ---- Step 3: Build prompt with ALL evidence ----
    if retrieved or live_news or not vector_ready:
        prompt = _build_rag_prompt(
            user_article, ml_prediction, retrieved,
            live_news_hits=live_news if live_news else None,
        )
    else:
        # No local store, no live news, no hits — fallback
        prompt = f"""You are a fact-checking editor. Analyze this article:
{user_article[:2000]}

Our ML model (style-based) says: {ml_prediction}.

Determine if this is factually TRUE, FAKE, or UNVERIFIED. Use UNVERIFIED if you cannot confidently verify or debunk the claims. Explain in 3-5 sentences.

YOUR RESPONSE FORMAT:
First line MUST be exactly: VERDICT: TRUE / FAKE / UNVERIFIED
Then provide your reasoning."""
        retrieved = []

    # ---- Step 4: Gemini synthesis ----
    rag_verdict = call_gemini(prompt)
    rag_label = _parse_rag_verdict(rag_verdict)

    return {
        "rag_verdict": rag_verdict,
        "rag_label": rag_label,
        "retrieved_articles": retrieved,
        "live_news_articles": live_news,
        "vector_store_used": vector_ready,
        "live_search_used": live_search_used,
    }


# ---------------------------------------------------------------------------
# Chat follow-up (called from chat_submit view)
# ---------------------------------------------------------------------------

def run_chat(
    user_question: str,
    original_article: str,
    ml_prediction: str,
    rag_verdict: str,
    retrieved_articles: List[Dict],
    chat_history: List[Dict],
) -> str:
    """
    Answer a follow-up question about the analysis.
    Uses the full original article + retrieved evidence + prior verdict.
    """
    if not GEMINI_API_KEY:
        return "Chat unavailable — Gemini API key not configured."

    # Build evidence summary
    evidence_summary = ""
    for i, hit in enumerate(retrieved_articles[:5], 1):
        evidence_summary += (
            f"\n[Retrieved {i}] Label: {hit['label']}, "
            f"Source: {hit['source']}, Text: {hit['text'][:400]}...\n"
        )

    prompt = f"""You are a helpful AI assistant for a Fake News Detection app.

The user previously submitted this article:
--- ORIGINAL ARTICLE ---
{original_article[:2500]}
--- END ARTICLE ---

Our ML model said: {ml_prediction}
Our RAG fact-checking verdict was: {rag_verdict}

Evidence retrieved from our database:
{evidence_summary if evidence_summary else 'No similar articles found.'}

The user is now asking a follow-up question. Answer directly using the article text,
retrieved evidence, and verdict above. Do NOT tell them to read the articles themselves.
Give them the best answer you can based on the information provided.

Chat history:
"""
    for msg in chat_history:
        prompt += f"\n{msg['role'].capitalize()}: {msg['content']}"

    prompt += f"\nUser: {user_question}\nAssistant:"

    return call_gemini(prompt)