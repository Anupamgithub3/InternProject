"""
refresh_cache.py — Periodically refresh the recent news cache in ChromaDB.

Usage:
    python mainapp/refresh_cache.py

This script:
  1. Fetches top headlines from NewsAPI
  2. Embeds them with sentence-transformers
  3. Upserts into the 'news_articles' ChromaDB collection with source='news_cache'
  4. Removes articles older than 7 days

Run this via a cron job / scheduled task every 6 hours.
"""

import os
import sys
import time
from datetime import datetime, timedelta

import requests
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings as ChromaSettings
from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
NEWS_CACHE_TTL_DAYS = 7
MAX_ARTICLES_PER_REFRESH = 100

load_dotenv(os.path.join(BASE_DIR, ".env"))
NEWS_API_KEY = os.getenv("NEWS_API_KEY")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  Fake News RAG — News Cache Refresher")
    print("=" * 60)

    if not NEWS_API_KEY or NEWS_API_KEY == "your_news_api_key_here":
        print("ERROR: NEWS_API_KEY not set in .env")
        print("News cache refresh requires a valid NewsAPI key.")
        sys.exit(0)

    if not os.path.exists(CHROMA_PATH):
        print("ERROR: ChromaDB not found. Run build_vector_store.py first.")
        sys.exit(1)

    # --- 1. Load embedding model ---
    print("[1/4] Loading embedding model...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    print("  Done.\n")

    # --- 2. Connect to ChromaDB ---
    print("[2/4] Connecting to ChromaDB...")
    client = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    collection = client.get_or_create_collection(
        name="news_articles",
        metadata={"hnsw:space": "cosine"},
    )
    print(f"  Collection has {collection.count():,} documents.\n")

    # --- 3. Fetch live news ---
    print("[3/4] Fetching top headlines from NewsAPI...")
    all_articles = []

    # Fetch multiple categories for diversity
    categories = ["general", "business", "technology", "science", "health"]
    for category in categories:
        try:
            url = (
                f"https://newsapi.org/v2/top-headlines"
                f"?category={category}&language=en&pageSize=20&apiKey={NEWS_API_KEY}"
            )
            resp = requests.get(url, timeout=15)
            data = resp.json()
            if data.get("status") == "ok":
                articles = data.get("articles", [])
                all_articles.extend(articles)
                print(f"  Fetched {len(articles)} articles from '{category}' category")
            else:
                print(f"  Warning: {category} returned status={data.get('status')}")
        except Exception as e:
            print(f"  Error fetching '{category}': {e}")

        time.sleep(0.5)  # Rate-limit courtesy

    if not all_articles:
        print("  No articles fetched. Exiting.")
        sys.exit(0)

    # Deduplicate by title
    seen_titles = set()
    unique_articles = []
    for a in all_articles:
        title = a.get("title", "")
        if title and title not in seen_titles:
            seen_titles.add(title)
            unique_articles.append(a)

    unique_articles = unique_articles[:MAX_ARTICLES_PER_REFRESH]
    print(f"  Total unique articles: {len(unique_articles)}\n")

    # --- 4. Embed and upsert ---
    print("[4/4] Embedding and upserting into ChromaDB...")
    now = datetime.utcnow().isoformat()
    batch_texts = []
    batch_ids = []
    batch_metadatas = []

    for i, article in enumerate(unique_articles):
        title = article.get("title", "")
        description = article.get("description") or ""
        content = article.get("content") or ""
        url = article.get("url", "")
        published = article.get("publishedAt", now)

        # Combine title + description + content for the document
        doc_text = f"{title}. {description}. {content}"[:2000]

        if not doc_text.strip():
            continue

        batch_texts.append(doc_text)
        batch_ids.append(f"news_{published}_{i}")
        batch_metadatas.append(
            {
                "label": "NEWS_CACHE",
                "source": "news_cache",
                "title": title,
                "url": url,
                "published_at": published,
                "cached_at": now,
            }
        )

    if not batch_texts:
        print("  No valid articles to store. Exiting.")
        sys.exit(0)

    print(f"  Embedding {len(batch_texts)} articles...")
    embeddings = model.encode(batch_texts, convert_to_numpy=True, show_progress_bar=False).tolist()

    print("  Upserting into ChromaDB...")
    collection.upsert(
        ids=batch_ids,
        embeddings=embeddings,
        documents=batch_texts,
        metadatas=batch_metadatas,
    )

    # --- Cleanup: Remove expired cache entries (> 7 days old) ---
    print("  Cleaning up expired cache entries...")
    cutoff = (datetime.utcnow() - timedelta(days=NEWS_CACHE_TTL_DAYS)).isoformat()

    try:
        all_meta = collection.get(include=["metadatas"])
        expired_ids = []
        if all_meta and all_meta.get("ids"):
            for j, doc_id in enumerate(all_meta["ids"]):
                meta = all_meta["metadatas"][j] if all_meta.get("metadatas") else {}
                if meta.get("source") == "news_cache":
                    cached_at = meta.get("cached_at", "")
                    if cached_at and cached_at < cutoff:
                        expired_ids.append(doc_id)

        if expired_ids:
            collection.delete(ids=expired_ids)
            print(f"  Removed {len(expired_ids)} expired cache entries.")
        else:
            print("  No expired entries to remove.")
    except Exception as e:
        print(f"  Cleanup warning: {e}")

    total = collection.count()
    print(f"\n  Collection now has {total:,} documents.")
    print("=" * 60)
    print("  NEWS CACHE REFRESH COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()