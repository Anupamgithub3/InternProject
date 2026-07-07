"""
build_vector_store.py — One-time script to embed the Fake.csv / True.csv datasets
into a local ChromaDB vector store for RAG retrieval.

Usage:
    python build_vector_store.py

This will:
  1. Load Fake.csv and True.csv
  2. Clean the text
  3. Embed all articles using sentence-transformers
  4. Store in ChromaDB at ./chroma_db/

⚠️  This will take several minutes with ~45K articles. Run once.
"""

import os
import sys
import time
import pandas as pd
import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_db")
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
BATCH_SIZE = 256  # How many articles to embed at once
CSV_MAX_ROWS = None  # Set to an integer to limit rows for testing

FAKE_CSV = os.path.join(BASE_DIR, "Fake.csv")
TRUE_CSV = os.path.join(BASE_DIR, "True.csv")

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("  Fake News RAG — Vector Store Builder")
    print("=" * 60)

    # --- 1. Load CSVs ---
    print("\n[1/5] Loading datasets...")
    if not os.path.exists(FAKE_CSV):
        print(f"ERROR: {FAKE_CSV} not found!")
        sys.exit(1)
    if not os.path.exists(TRUE_CSV):
        print(f"ERROR: {TRUE_CSV} not found!")
        sys.exit(1)

    df_fake = pd.read_csv(FAKE_CSV, nrows=CSV_MAX_ROWS)
    df_true = pd.read_csv(TRUE_CSV, nrows=CSV_MAX_ROWS)

    print(f"  Fake.csv:  {len(df_fake):,} articles")
    print(f"  True.csv:  {len(df_true):,} articles")

    # Use the 'text' column (same as train_model.py)
    df_fake["label"] = "FAKE"
    df_fake["source"] = "labeled_csv"
    df_true["label"] = "TRUE"
    df_true["source"] = "labeled_csv"

    # Combine
    df = pd.concat(
        [df_fake[["text", "label", "source"]], df_true[["text", "label", "source"]]],
        axis=0,
    ).reset_index(drop=True)

    # Shuffle so FAKE/TRUE are interleaved
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    total = len(df)
    print(f"  Total combined: {total:,} articles\n")

    # --- 2. Load embedding model ---
    print("[2/5] Loading embedding model (all-MiniLM-L6-v2)...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    print("  Done.\n")

    # --- 3. Create / reset ChromaDB ---
    print(f"[3/5] Setting up ChromaDB at {CHROMA_PATH}...")
    if os.path.exists(CHROMA_PATH):
        import shutil
        print("  Removing existing vector store...")
        shutil.rmtree(CHROMA_PATH)

    client = chromadb.PersistentClient(
        path=CHROMA_PATH,
        settings=ChromaSettings(anonymized_telemetry=False),
    )
    collection = client.create_collection(
        name="news_articles",
        metadata={"hnsw:space": "cosine"},
    )
    print("  Done.\n")

    # --- 4. Embed & store in batches ---
    print(f"[4/5] Embedding and storing {total:,} articles (batch size: {BATCH_SIZE})...")
    texts = df["text"].fillna("").tolist()
    labels = df["label"].tolist()
    sources = df["source"].tolist()
    titles = df.get("title", pd.Series([""] * total)).fillna("").tolist()

    # If title column doesn't exist, use first 80 chars of text as title
    if "title" not in df.columns:
        titles = [t[:80] + ("..." if len(t) > 80 else "") for t in texts]

    start_time = time.time()
    stored = 0

    for i in range(0, total, BATCH_SIZE):
        batch_end = min(i + BATCH_SIZE, total)
        batch_texts = texts[i:batch_end]
        batch_labels = labels[i:batch_end]
        batch_sources = sources[i:batch_end]
        batch_titles = titles[i:batch_end]

        # Embed
        embeddings = model.encode(
            batch_texts,
            convert_to_numpy=True,
            show_progress_bar=False,
        ).tolist()

        # Build IDs and metadatas
        ids = [f"csv_{j}" for j in range(i, batch_end)]
        metadatas = [
            {"label": batch_labels[k], "source": batch_sources[k], "title": batch_titles[k]}
            for k in range(len(batch_texts))
        ]

        # Add to ChromaDB
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=batch_texts,
            metadatas=metadatas,
        )

        stored = batch_end
        elapsed = time.time() - start_time
        rate = stored / elapsed if elapsed > 0 else 0
        pct = (stored / total) * 100
        eta = (total - stored) / rate if rate > 0 else 0
        print(
            f"  [{stored:,}/{total:,} ({pct:.1f}%)]  "
            f"{rate:.0f} arts/sec  ETA: {eta:.0f}s",
            end="\r",
        )

    elapsed = time.time() - start_time
    print(f"\n  Stored {stored:,} articles in {elapsed:.1f}s ({stored/elapsed:.0f} arts/sec)\n")

    # --- 5. Verify ---
    print("[5/5] Verifying...")
    count = collection.count()
    print(f"  Collection 'news_articles' contains {count:,} documents.")
    print(f"  Vector store location: {CHROMA_PATH}")

    # Sample query test
    print("\n  Running sample query...")
    sample_embedding = model.encode(["breaking news today"], convert_to_numpy=True).tolist()
    results = collection.query(query_embeddings=sample_embedding, n_results=3)
    if results and results.get("ids"):
        print(f"  Sample query returned {len(results['ids'][0])} results — vector store is working!")
    else:
        print("  WARNING: Sample query returned no results.")

    print("\n" + "=" * 60)
    print("  BUILD COMPLETE — RAG vector store is ready.")
    print("=" * 60)


if __name__ == "__main__":
    main()