# Fake News Detection: In-Depth RAG Implementation Guide

This document explains the architecture and inner workings of the **Fake News Detection** project. It focuses in detail on how **Retrieval-Augmented Generation (RAG)** is implemented manually using raw SDKs rather than conventional LangChain frameworks, explaining the technical trade-offs and structural workflows.

---

## 1. Project Architecture Overview

The platform uses a **hybrid dual-stage pipeline** to verify news articles:

```
                  ┌──────────────────────┐
                  │ User News Submission │
                  └──────────┬───────────┘
                             │
              ┌──────────────┴──────────────┐
              ▼                             ▼
   [Stage 1: Stylistic ML]        [Stage 2: Factual RAG]
   - Word Preprocessing           - Embedding (all-MiniLM-L6-v2)
   - TF-IDF Vectorization         - ChromaDB (Local Semantic Search)
   - NewsAPI (Live Web Fact Search) - NewsAPI (Live Web Fact Search)
              │                             │
              └──────────────┬──────────────┘
                             ▼
                 ┌──────────────────────┐
                 │   Gemini 2.5 Flash   │
                 │ (Verdict Synthesis)  │
                 └──────────┬───────────┘
                            ▼
      { VERDICT: TRUE | FAKE | UNVERIFIED }
```

1. **Stage 1 — Style-Based Machine Learning Classifier:** Runs a Logistic Regression model trained on TF-IDF features. It judges the *writing style* of the text (sensationalism, syntax, punctuation density) and labels it `True News` or `Fake News`.
2. **Stage 2 — Fact-Based RAG Verification Layer:** Performs semantic and keyword search against a local database (ChromaDB) and the live web (NewsAPI) to retrieve context. It passes the article, the ML label, and the retrieved context to **Google Gemini 2.5 Flash** to synthesize a final factual verdict (`TRUE`, `FAKE`, or `UNVERIFIED`).

---

## 2. In-Depth Manual RAG vs. Conventional LangChain RAG

Most modern applications default to using **LangChain** for RAG pipelines. This project purposefully eschews LangChain, implementing the entire pipeline manually. 

### Why LangChain was not used
* **Precision Control over Context Injection:** Standard LangChain retrievers (like `RetrievalQA`) query a single vector store, format the documents, and dump them into a prompt. In this project, we prioritize **Live NewsAPI results** over static historic dataset matches.
* **Complex Multi-Phase Search Logic:** The live web retrieval is a custom two-phase search (Exact Phrase Search $\rightarrow$ Keyword Fallback) that would require overriding LangChain's internal abstractions.
* **Minimal Overheads & Low Latency:** Direct API usage of `chromadb`, `sentence-transformers`, and `google-genai` bypasses the multi-layer wrappers of LangChain, making debugging and stack traces straightforward.

### Component-by-Component Mapping

| RAG Component | This Project (Manual SDK Approach) | LangChain Equivalent |
| :--- | :--- | :--- |
| **Embedding Generation** | `SentenceTransformer("all-MiniLM-L6-v2")` | `HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")` |
| **Vector Store** | `chromadb.PersistentClient(path="./chroma_db")` | `Chroma(persist_directory="./chroma_db", embedding_function=...)` |
| **Semantic Retrieval** | `collection.query(query_embeddings=[...], n_results=5)` | `retriever = vectorstore.as_retriever(search_kwargs={"k": 5})` |
| **Live Web Search** | Custom `search_live_news()` via raw requests | Custom LangChain tool / agent bound to `AgentExecutor` |
| **Prompt Composability** | Python f-strings with custom blocks | `ChatPromptTemplate.from_messages([...])` |
| **Synthesis / LLM Call** | `genai.Client(api_key=...).models.generate_content(...)` | `ChatGoogleGenerativeAI(model="gemini-2.5-flash")` |
| **Response Parsing** | Custom regex parser `_parse_rag_verdict()` | `StrOutputParser()` or `PydanticOutputParser` |
| **Session Memory** | Manual dict tracking in Django sessions | `ConversationBufferMemory()` |
| **Complete Chain** | Custom orchestrator `run_rag_pipeline()` | `rag_chain = {"context": retriever, ...} | prompt | llm | parser` |

---

## 3. Step-by-Step RAG Execution Flow

Here is how the manual RAG pipeline is implemented in [mainapp/rag_engine.py](file:///c:/Machine%20learning/Projects/Fake-News-detection/mainapp/rag_engine.py):

### Step 1: Text Embedding (Local)
When a user submits an article, the raw text is embedded into a dense 384-dimensional vector using `all-MiniLM-L6-v2`:
```python
def embed_texts(texts: List[str]) -> List[List[float]]:
    model = _get_embedding_model() # Lazy-loaded SentenceTransformer
    embeddings = model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
    return embeddings.tolist()
```

### Step 2: Local ChromaDB Semantic Search
The query embedding is searched against the local `ChromaDB` containing pre-embedded historical training articles (`Fake.csv` / `True.csv` datasets).
* Similarities are computed via **cosine distance** (`hnsw:space: cosine`).
* Results are filtered using a strict similarity threshold of `0.3` (calculated as `1.0 - cosine_distance`).
* This step identifies similar stories from the training dataset to spot known writing patterns or historical hoaxes.

### Step 3: Two-Phase Live NewsAPI Retrieval
Since news is dynamic, local vector databases miss recent real-world events. The pipeline initiates a custom search against NewsAPI using two distinct phases:

1. **Phase 1 — Exact Phrase Search:**
   * Specific, searchable sentences or named entities are extracted (e.g., the first 8-12 words of the lede, capitalize word combinations).
   * It queries NewsAPI for these quoted phrases (`"Biden signs infrastructure bill"`) to find articles covering the *exact same story*.
2. **Phase 2 — Keyword Fallback:**
   * If Phase 1 returns fewer than 3 results, it falls back to keyword extraction.
   * Stopwords are stripped out, word-frequency is computed, and a boolean query (`Word1 OR Word2 OR Word3`) is sent to NewsAPI.
   * Results are deduplicated by their URLs.

### Step 4: Evidence Prioritization Prompt Construction
The manual orchestrator compiles the evidence blocks with explicit instructions telling the LLM how to weigh each source:
* **Primary Evidence:** Live NewsAPI results (current state of the web).
* **Secondary Evidence:** ChromaDB pattern matches (historical dataset context).

The prompt explicitly dictates the three possible verdict classifications:
* `TRUE`: Facts are corroborated by live reputable outlets.
* `FAKE`: Live sources actively contradict the claims, or events are completely fabricated.
* `UNVERIFIED`: Insufficient evidence to prove/debunk, breaking news with mixed reporting, or query match ambiguity.

### Step 5: Gemini Synthesis & Custom Parsing
The prompt is dispatched to `gemini-2.5-flash`. The returned structured text is parsed using a regex parser (`_parse_rag_verdict()`) to capture the exact verdict category:
```python
match = re.match(
    r"^(?:VERDICT|FINAL VERDICT|RAG VERDICT)\s*:\s*(TRUE|FAKE|UNVERIFIED)",
    first_line,
    re.IGNORECASE,
)
```
This verdict along with all retrieved context is then cached in memory (with a 5-minute TTL) and stored in the Django session.

---

## 4. Conversation Memory Integration (Django Sessions)

To support follow-up chat conversations about the article without repeating the expensive embedding and web-search APIs, we bypass LangChain's memory classes and leverage **Django's server-side session store**:
1. Upon initial submission, the analysis result (retrieved articles, user text, and ML labels) is saved in `request.session["analysis_context"]`.
2. Follow-up chat queries in `views.py` fetch the context dictionary and feed it straight into the chat prompt builder `run_chat()`.
3. The conversation history is maintained simply as a list of dictionaries (`[{"role": "user", "content": "..."}]`) serialized directly into `request.session["chat_history"]`.
