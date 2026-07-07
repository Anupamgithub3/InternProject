# Fake News Detection — Interview Preparation Document

---

## Table of Contents
1. [Project Overview](#1-project-overview)
2. [Tech Stack](#2-tech-stack)
3. [What is RAG?](#3-what-is-rag)
   - 3.1 The Core Problem RAG Solves
   - 3.2 How RAG Works — Concept
   - 3.3 RAG Pipeline Flow (General)
   - 3.4 RAG Pipeline Flow in This Project
4. [Classification Algorithms — Complete Guide](#4-classification-algorithms--complete-guide)
   - 4.1 What is Classification?
   - 4.2 Logistic Regression
   - 4.3 Decision Tree
   - 4.4 Random Forest
   - 4.5 Support Vector Machine (SVM)
   - 4.6 K-Nearest Neighbors (KNN)
   - 4.7 Naive Bayes
   - 4.8 Gradient Boosting (XGBoost / LightGBM)
   - 4.9 Neural Networks / Deep Learning
   - 4.10 When to Use Which Algorithm
   - 4.11 How ML is Used in This Project
5. [System Architecture — Deep Dive](#5-system-architecture--deep-dive)
   - 5.1 Stage 1: Classical ML Classifier
   - 5.2 Stage 2: RAG Factual Verification
   - 5.3 End-to-End Flow
6. [Dataset & Preprocessing](#6-dataset--preprocessing)
7. [Vector Store & Embeddings](#7-vector-store--embeddings)
8. [LLM Integration (Gemini)](#8-llm-integration-gemini)
9. [Interview Questions & Answers](#9-interview-questions--answers)
   - 9.1 Core ML & NLP
   - 9.2 RAG & Vector Databases
   - 9.3 System Design
   - 9.4 Deep Technical
   - 9.5 Behavioral / Project Experience

---

## 1. Project Overview

A Django web application that detects whether a news article is real or fake using a **two-stage hybrid pipeline**:

- **Stage 1 — Style Analysis**: A classical ML model (TF-IDF + Logistic Regression) analyzes writing style and linguistic patterns.
- **Stage 2 — Factual Verification**: A RAG (Retrieval-Augmented Generation) pipeline retrieves real-world evidence from both a local ChromaDB vector store and live NewsAPI results, then feeds everything to Google Gemini 2.5 Flash for a final verdict.

The result is three-way classification: **TRUE / FAKE / UNVERIFIED**, with a supporting explanation and evidence cards. Users can also ask follow-up questions via a built-in chat interface.

---

## 2. Tech Stack

| Layer | Technology | Why It Was Used |
|---|---|---|
| Web Framework | Django 5.x | Rapid development, session management for chat context |
| ML Classifier | scikit-learn (`TfidfVectorizer` + `LogisticRegression`) | Fast, interpretable baseline; no GPU needed |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Lightweight, high-quality semantic embeddings |
| Vector Database | ChromaDB (local persistent) | Zero-infrastructure local vector store with HNSW cosine search |
| LLM | Google Gemini 2.5 Flash (`google-genai`) | Powerful reasoning + synthesis over structured evidence prompts |
| Live News | NewsAPI (`requests`) | Real-time article retrieval to fact-check against current events |
| Data Processing | `pandas` | CSV loading and dataset preparation |
| Environment | `python-dotenv` | Secure API key management |
| Serialization | `pickle` | Save and load trained ML model and vectorizer |

---

## 3. What is RAG?

### 3.1 The Core Problem RAG Solves

Large Language Models (LLMs) like Gemini or GPT have two fundamental limitations:

| Problem | Description |
|---|---|
| **Knowledge cutoff** | The model's knowledge is frozen at its training date. It doesn't know what happened yesterday. |
| **Hallucination** | When the model doesn't know something, it may confidently generate a plausible-sounding but completely wrong answer. |
| **No source attribution** | The model can't tell you *where* its answer came from, making it hard to trust or verify. |

**RAG (Retrieval-Augmented Generation)** solves all three by fetching real, up-to-date documents at query time and handing them to the LLM as context — so the LLM reasons from *evidence*, not memory.

---

### 3.2 How RAG Works — Concept

The fundamental idea:

> Instead of asking the LLM "What do you know about X?",  
> you first *retrieve* relevant documents about X,  
> then ask the LLM "Given *these documents*, answer X."

This turns the LLM from a closed-book test taker into an open-book researcher.

**Three core components in any RAG system:**

```
┌─────────────────┐    ┌──────────────────────┐    ┌─────────────────┐
│   KNOWLEDGE     │    │      RETRIEVER        │    │    GENERATOR    │
│     BASE        │───▶│  (finds relevant      │───▶│  (LLM reasons  │
│ (documents,     │    │   documents for       │    │   over retrieved│
│  databases,     │    │   the query)          │    │   evidence)     │
│  live APIs)     │    └──────────────────────┘    └─────────────────┘
└─────────────────┘
```

---

### 3.3 RAG Pipeline Flow (General)

This is the standard RAG pipeline used across the industry:

```
OFFLINE (done once / periodically):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  Raw Documents (PDFs, articles, CSVs, web pages)
            │
            ▼
    [1] CHUNKING
    Split documents into smaller passages
    (e.g., 256–512 tokens each)
            │
            ▼
    [2] EMBEDDING
    Convert each chunk into a dense vector
    using an embedding model (e.g., all-MiniLM-L6-v2)
    Each chunk → [0.12, -0.45, 0.87, ...] (384 numbers)
            │
            ▼
    [3] VECTOR STORE
    Store all vectors + original text + metadata
    in a vector database (ChromaDB, Pinecone, FAISS...)
    This is your searchable knowledge base.


ONLINE (happens on every user query):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  User Query: "Is this article about Biden true?"
            │
            ▼
    [4] QUERY EMBEDDING
    Embed the user's query using the SAME
    embedding model used during indexing
    Query → [0.09, -0.41, 0.91, ...] (same 384 dimensions)
            │
            ▼
    [5] SIMILARITY SEARCH
    Find the top-K vectors in the vector store
    that are closest to the query vector
    (using cosine similarity or dot product)
    → Returns K most relevant document chunks
            │
            ▼
    [6] PROMPT CONSTRUCTION
    Build a structured prompt:
    ┌──────────────────────────────────────────┐
    │ SYSTEM: You are a fact-checking editor.  │
    │                                          │
    │ CONTEXT (retrieved evidence):            │
    │   [Doc 1]: "Biden signed the bill on..." │
    │   [Doc 2]: "Reuters reports that..."     │
    │   [Doc 3]: "According to AP News..."     │
    │                                          │
    │ QUESTION: Is this article TRUE or FAKE?  │
    │ Article: "..."                           │
    └──────────────────────────────────────────┘
            │
            ▼
    [7] LLM GENERATION
    LLM reads the evidence + question and
    generates a grounded, cited answer
            │
            ▼
    [8] RESPONSE TO USER
    "VERDICT: TRUE — Live sources from Reuters
    and AP confirm that Biden signed this bill
    on March 5th. The key facts in the article
    match verified reporting."
```

**Why this beats a plain LLM call:**
- The LLM's answer is grounded in real retrieved documents
- You can show the user the sources (evidence cards in the UI)
- The LLM is less likely to hallucinate when given concrete context
- The knowledge base can be updated without retraining the LLM

---

### 3.4 RAG Pipeline Flow in This Project

This project uses a **dual-source RAG** — two separate retrieval sources feed into one Gemini prompt:

```
User submits article
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│                    RAG PIPELINE                           │
│                                                           │
│  Article text                                             │
│      │                                                    │
│      ├──[Embed]── all-MiniLM-L6-v2 ──▶ Query Vector      │
│      │                                      │             │
│      │                           ┌──────────┘             │
│      │                           ▼                        │
│      │                ┌─────────────────────┐             │
│      │                │   ChromaDB          │             │
│      │                │   Semantic Search   │             │
│      │                │   (HNSW cosine)     │             │
│      │                │   ~45K articles     │             │
│      │                │   threshold = 0.3   │             │
│      │                └─────────┬───────────┘             │
│      │                          │ Top-5 similar articles  │
│      │                          │ (labeled FAKE / TRUE)   │
│      │                          ▼                         │
│      │              [SOURCE A — Local DB Evidence]        │
│      │                                                    │
│      ├──[Extract Phrases]──▶ Named entities + lede        │
│      │                            │                       │
│      │                            ▼                       │
│      │                   Phase 1: Exact phrase search     │
│      │                   "Donald Trump signs bill"        │
│      │                            │                       │
│      │                            ▼                       │
│      │                        NewsAPI                     │
│      │                    /v2/everything                  │
│      │                            │                       │
│      │              < 4 results? ─┤                       │
│      │                            │ Yes                   │
│      │                            ▼                       │
│      │                   Phase 2: Keyword fallback        │
│      │                   economy OR inflation OR...       │
│      │                            │                       │
│      │                            ▼                       │
│      │              [SOURCE B — Live News Evidence]       │
│      │                    Up to 6 live articles           │
│      │                                                    │
│      ▼                                                    │
│   ML Prediction: "Fake News" / "True News"               │
│      │                                                    │
│      ▼                                                    │
│   ┌──────────────────────────────────────────────────┐   │
│   │          PROMPT CONSTRUCTION                     │   │
│   │                                                  │   │
│   │  Role: Senior fact-checking editor               │   │
│   │  Article: [user's text, first 2000 chars]        │   │
│   │  ML Prediction: "Fake News"                      │   │
│   │                                                  │   │
│   │  [LIVE NEWS — PRIMARY EVIDENCE]                  │   │
│   │    LIVE-1: Reuters | "Biden signs..."            │   │
│   │    LIVE-2: AP News | "Congress passes..."        │   │
│   │    ...                                           │   │
│   │                                                  │   │
│   │  [LOCAL DB — SECONDARY EVIDENCE]                 │   │
│   │    DB-1: Label=FAKE | Similarity=0.82 | "..."    │   │
│   │    DB-2: Label=TRUE | Similarity=0.74 | "..."    │   │
│   │    ...                                           │   │
│   │                                                  │   │
│   │  Verdict rules: TRUE / FAKE / UNVERIFIED         │   │
│   │  Format: First line = "VERDICT: X"              │   │
│   └──────────────┬───────────────────────────────────┘   │
│                  │                                        │
│                  ▼                                        │
│           Gemini 2.5 Flash                               │
│                  │                                        │
│                  ▼                                        │
│   Raw response: "VERDICT: TRUE\nLive sources from..."    │
│                  │                                        │
│                  ▼                                        │
│   _parse_rag_verdict() → label = "TRUE"                  │
│                                                           │
└───────────────────────────────────────────────────────────┘
        │
        ▼
  Render result page:
  ✅ ML Badge: "True News"
  ✅ RAG Badge: "TRUE"
  📰 Evidence cards (DB matches + live news with source URLs)
  💬 Chat box for follow-up questions
```

**Key difference from a standard RAG system:**  
Most RAG systems have one retrieval source. This project has **two retrieval sources** (local ChromaDB + live NewsAPI) that serve different purposes:

| Source | Type | Purpose | Freshness |
|---|---|---|---|
| ChromaDB (labeled_csv) | Static | Detect known fake-news writing patterns | Historical |
| ChromaDB (news_cache) | Periodic | Recent headlines context | Refreshed every 6h |
| NewsAPI (live) | Real-time | Fact-check against current reporting | Right now |

The prompt explicitly instructs Gemini to treat live NewsAPI results as **primary** evidence and local DB matches as **secondary** — because real-time sources are more reliable for factual verification.

---

## 4. Classification Algorithms — Complete Guide

---

### 4.1 What is Classification?

Classification is a supervised ML task where the model learns to assign an input to one of a fixed set of categories (classes).

```
Input (features)  ──▶  Model  ──▶  Output (class label)

"This article..."  ──▶  LR   ──▶  "Fake" or "True"
```

**Two types:**
- **Binary classification**: 2 classes (Fake vs True — what this project does)
- **Multi-class classification**: 3+ classes (e.g., Politics / Sports / Tech)

**Key concepts to know:**

| Term | Meaning |
|---|---|
| Feature vector | Numerical representation of input (e.g., TF-IDF scores) |
| Decision boundary | The line/surface the model draws to separate classes |
| Overfitting | Model memorizes training data, fails on new data |
| Underfitting | Model too simple, can't capture the pattern |
| Bias-variance tradeoff | Simple models = high bias; complex models = high variance |

---

### 4.2 Logistic Regression

**What it is**: Despite the name, it is a *classification* algorithm, not regression. It models the probability that an input belongs to a class using the sigmoid function.

**How it works:**
```
Step 1: Compute a weighted sum of input features
        z = w₁x₁ + w₂x₂ + ... + wₙxₙ + b

Step 2: Pass through sigmoid to get probability
        P(Fake) = 1 / (1 + e^(-z))     ← always between 0 and 1

Step 3: Apply threshold (default = 0.5)
        If P(Fake) > 0.5 → predict Fake
        If P(Fake) ≤ 0.5 → predict True

Step 4: During training, minimize Binary Cross-Entropy loss
        Loss = -[y·log(p) + (1-y)·log(1-p)]
        Adjust weights using gradient descent
```

**Decision boundary**: A hyperplane (straight line in 2D) — Logistic Regression is a **linear classifier**.

**Strengths:**
- Fast to train and predict
- Outputs calibrated probabilities (not just labels)
- Works extremely well on high-dimensional sparse data (like TF-IDF)
- Interpretable — you can look at feature weights to see which words drive predictions
- Regularization (L1/L2) built in to prevent overfitting

**Weaknesses:**
- Can't capture non-linear patterns without feature engineering
- Assumes features are independent (often violated in text)

**When to use:**
- High-dimensional sparse features (TF-IDF, bag-of-words)
- Need probability outputs, not just labels
- Interpretability is important
- Large datasets where training speed matters
- Strong baseline before trying complex models

**In this project**: Used as the style-based classifier on TF-IDF features. ~45K training samples with tens of thousands of TF-IDF features — Logistic Regression is the natural choice.

---

### 4.3 Decision Tree

**What it is**: A tree of if-else rules learned from data. Each internal node splits on a feature, each leaf node is a class label.

**How it works:**
```
                  [word "shocking" > 0?]
                   /              \
                 YES               NO
                 /                  \
       [word "BREAKING" > 0?]   [word "reuters" > 0?]
          /        \               /          \
        YES         NO           YES           NO
         ↓           ↓            ↓             ↓
       FAKE        TRUE         TRUE          FAKE
```

At each node, the algorithm picks the split that maximizes **information gain** (how much it reduces entropy/impurity in the resulting subsets).

**Gini Impurity**: `1 - Σ(pᵢ²)` — measures how mixed the classes are at a node. Lower = purer.

**Strengths:**
- Very interpretable — you can visualize the rules
- No feature scaling needed
- Handles non-linear patterns
- Fast prediction

**Weaknesses:**
- Prone to overfitting (trees grow too deep and memorize training data)
- Unstable — small changes in data → very different tree
- Bad on high-dimensional sparse data (TF-IDF)

**When to use:**
- Small datasets with clear rule-based patterns
- Need interpretability / explainability
- Mix of numeric and categorical features
- As a base learner inside ensembles (Random Forest, XGBoost)

---

### 4.4 Random Forest

**What it is**: An **ensemble** of many Decision Trees trained in parallel on random subsets of data and features. Final prediction = majority vote across all trees.

**How it works:**
```
Training data (N samples)
         │
   ┌─────┼──────┐
   ▼     ▼      ▼
 Tree1  Tree2  Tree3  ...  TreeK     ← each trained on a bootstrap sample
   │     │      │          │            each node splits on random subset of features
   ▼     ▼      ▼          ▼
 FAKE   TRUE   FAKE  ...  FAKE
         │
         ▼
   Majority Vote → FAKE  (3 out of 4 say FAKE)
```

The randomness (bootstrap sampling + random feature subsets) makes each tree different — their errors are uncorrelated, so averaging them cancels out mistakes.

**Strengths:**
- Much more accurate than a single Decision Tree
- Resistant to overfitting
- Handles missing values, mixed feature types
- Provides feature importance scores
- Parallelizable

**Weaknesses:**
- Slower than a single tree
- Less interpretable than a single tree (black-box ensemble)
- Not ideal for very high-dimensional sparse text features

**When to use:**
- Tabular data with mixed feature types
- When you need feature importance
- Medium-to-large datasets
- When a single Decision Tree overfits

---

### 4.5 Support Vector Machine (SVM)

**What it is**: Finds the **optimal hyperplane** that separates two classes with the **maximum margin** — the widest possible gap between the nearest points of each class (called support vectors).

**How it works:**
```
            ✕  ✕
         ✕        ← class 1 (True)
    ✕  ✕
           ════════════  ← decision boundary (maximum margin hyperplane)
    ○  ○
         ○        ← class 0 (Fake)
            ○  ○
```

For non-linearly-separable data, the **kernel trick** maps features to a higher-dimensional space where they become separable:
- **Linear kernel**: Works well on text (TF-IDF features are already high-dimensional)
- **RBF kernel**: Good for low-dimensional dense features
- **Polynomial kernel**: Captures polynomial feature interactions

**Strengths:**
- Very effective on high-dimensional text data (competitive with Logistic Regression)
- Works well with small-to-medium datasets
- Robust to outliers (only support vectors matter)

**Weaknesses:**
- Slow to train on very large datasets (O(n²) to O(n³))
- Probability calibration is not native (needs Platt scaling)
- Sensitive to feature scaling

**When to use:**
- Text classification (LinearSVC is very strong for NLP)
- Small-to-medium datasets (<100K samples)
- High-dimensional feature spaces
- When you need a strong baseline after Logistic Regression

---

### 4.6 K-Nearest Neighbors (KNN)

**What it is**: The simplest ML algorithm — to classify a new point, find the K most similar training examples and take a majority vote among their labels.

**How it works:**
```
New article vector → Find K nearest neighbors in training set
                     ↓
              [Fake, Fake, True, Fake, True]   (K=5)
                     ↓
              Vote: 3 Fake, 2 True → predict Fake
```

**Distance metrics**: Euclidean, cosine, Manhattan

**Strengths:**
- Zero training time (lazy learner — no model is built)
- Naturally handles multi-class
- Non-parametric — no assumptions about data distribution

**Weaknesses:**
- Very slow at prediction time on large datasets (computes distance to all training points)
- Terrible on high-dimensional sparse data (curse of dimensionality — distances become meaningless in high dimensions)
- Requires feature scaling
- Huge memory footprint (must store entire training set)

**When to use:**
- Small datasets
- Low-dimensional dense features
- Quick prototype / baseline
- Recommendation systems (conceptually similar)

**NOT suitable for this project**: TF-IDF features are high-dimensional and sparse — KNN would be both slow and inaccurate. Note: ChromaDB's semantic search is conceptually similar to KNN but uses efficient HNSW indexing on dense embeddings.

---

### 4.7 Naive Bayes

**What it is**: Applies Bayes' theorem with the "naive" assumption that all features are conditionally independent given the class.

**Bayes' theorem applied:**
```
P(Fake | article) ∝ P(article | Fake) × P(Fake)

P(article | Fake) = P(word₁|Fake) × P(word₂|Fake) × ... × P(wordₙ|Fake)
                    ← the "naive" independence assumption
```

**Variants for text:**
- **Multinomial NB**: Good for word counts / TF-IDF (most common for text)
- **Bernoulli NB**: Binary features (word present/absent)
- **Gaussian NB**: Continuous features

**Strengths:**
- Extremely fast to train (just count word frequencies per class)
- Works surprisingly well on text classification
- Great with very small datasets
- Probabilistic output

**Weaknesses:**
- Independence assumption is almost always violated in real text ("not good" is not the same as "not" + "good" independently)
- Poor probability calibration

**When to use:**
- Text classification baselines (spam detection, sentiment)
- Very small training datasets
- Real-time applications where training must be instant
- When interpretability of class-conditional word probabilities is useful

---

### 4.8 Gradient Boosting (XGBoost / LightGBM)

**What it is**: An ensemble that builds trees **sequentially**, where each new tree corrects the errors of the previous ones. Combines many weak learners into a strong learner.

**How it works:**
```
Start: predict the mean (dumb baseline)
         │
         ▼
Tree 1: Learns to predict the residual errors of the baseline
         │
         ▼
Tree 2: Learns to predict the residual errors of (baseline + Tree 1)
         │
         ▼
Tree 3: Learns to predict the residual errors of (baseline + Tree 1 + Tree 2)
         │
         ▼
  ... K trees later ...
         │
         ▼
Final prediction = baseline + Tree1 + Tree2 + ... + TreeK
                   (each tree's contribution is scaled by learning rate)
```

**Key hyperparameters:**
- `n_estimators`: Number of trees
- `learning_rate`: Shrinks each tree's contribution (smaller = more trees needed but better generalization)
- `max_depth`: Controls tree complexity
- `subsample`: Row sampling fraction (reduces variance)

**Strengths:**
- State-of-the-art on structured/tabular data
- Handles mixed feature types, missing values
- Feature importance built-in
- Very accurate

**Weaknesses:**
- Slow to train compared to Random Forest (sequential)
- Many hyperparameters to tune
- Not ideal for very high-dimensional sparse text (Random Forest/LR handle that better)
- Less interpretable

**When to use:**
- Tabular data competitions (XGBoost wins most Kaggle tabular challenges)
- When you need maximum accuracy on structured features
- Features are dense and low-to-medium dimensional
- After feature engineering on tabular data

---

### 4.9 Neural Networks / Deep Learning

**What it is**: Layers of interconnected neurons that learn hierarchical feature representations from raw input.

**For text classification:**
```
Input Text
    │
    ▼
[Embedding Layer]  → converts words to dense vectors
    │
    ▼
[LSTM / Transformer / CNN]  → captures sequential/contextual patterns
    │
    ▼
[Dense + Softmax]  → outputs class probabilities
```

**BERT / Transformer-based models** (current state-of-the-art for NLP):
- Pre-trained on massive text corpora
- Fine-tuned on your task with a classification head
- Understands context — "not good" ≠ "not" + "good"
- Example: `bert-base-uncased`, `roberta-base`, `distilbert`

**Strengths:**
- Highest accuracy on NLP tasks (BERT-based models)
- Learns features automatically — no manual feature engineering
- Captures semantic meaning, context, sarcasm, negation

**Weaknesses:**
- Requires GPU for training
- Much slower than classical ML
- Needs more data to outperform classical models
- Harder to interpret

**When to use:**
- Large datasets (>100K samples ideally)
- When accuracy is the top priority over speed/cost
- When writing style alone isn't enough (need semantic understanding)
- Production systems with GPU infrastructure

---

### 4.10 When to Use Which Algorithm

| Algorithm | Best For | Avoid When |
|---|---|---|
| **Logistic Regression** | High-dim sparse text (TF-IDF), fast baseline, need probabilities | Complex non-linear patterns |
| **Decision Tree** | Interpretable rules, small datasets, mixed feature types | High-dim data, need high accuracy |
| **Random Forest** | Tabular data, feature importance, medium datasets | Very high-dim sparse text |
| **SVM (Linear)** | Text classification, small-medium datasets | Very large datasets (slow training) |
| **KNN** | Small low-dim datasets, quick prototyping | High-dim, large datasets |
| **Naive Bayes** | Text baselines, tiny datasets, spam detection | When independence assumption is badly violated |
| **XGBoost/LightGBM** | Tabular structured data, Kaggle-style problems | Very high-dim sparse text |
| **BERT / Transformers** | Best NLP accuracy, semantic understanding | Limited compute, small datasets |

**Quick decision guide for NLP / text tasks:**

```
Is the dataset very small (<1K)?
    YES → Naive Bayes or SVM
    NO  ↓
Is the text high-dimensional sparse (TF-IDF)?
    YES → Logistic Regression or LinearSVC
    NO  ↓
Do you have dense embeddings (BERT, SentenceTransformers)?
    YES → Logistic Regression or MLP on top of embeddings
    NO  ↓
Do you have a GPU and >50K samples?
    YES → Fine-tune BERT/RoBERTa
    NO  → XGBoost on engineered features
```

---

### 4.11 How ML is Used in This Project

This project uses ML at **two distinct levels** — classical ML for style detection, and embedding-based similarity for retrieval.

#### Level 1 — Supervised Classification (TF-IDF + Logistic Regression)

```
Task: Binary text classification
      Input:  raw article text
      Output: 0 (Fake) or 1 (True)

Why Logistic Regression was chosen over alternatives:

  ✅ TF-IDF → tens of thousands of sparse features
     → LR handles sparse high-dim features natively

  ✅ ~45K training samples
     → Large enough for LR, not large enough to justify BERT fine-tuning

  ✅ Speed matters (web app — must respond in milliseconds)
     → LR.predict() is near-instant; BERT is 10–100x slower

  ✅ Style patterns are largely linear
     → "shocking", "BREAKING", "you won't believe" → high fake probability
     → These are additive word-level signals that LR captures perfectly

  ✅ Interpretable
     → Can inspect weights to see which words drive FAKE vs TRUE predictions

Alternative models considered vs chosen:
┌──────────────┬───────────────┬──────────────────────────────────────┐
│  Model       │  Why skipped  │  When it would make sense            │
├──────────────┼───────────────┼──────────────────────────────────────┤
│ Naive Bayes  │ LR is more    │ If dataset was <5K samples           │
│              │ accurate      │                                      │
├──────────────┼───────────────┼──────────────────────────────────────┤
│ Random Forest│ Sparse TF-IDF │ If features were dense tabular data  │
│              │ doesn't suit  │ (word count, sentiment score, etc.)  │
│              │ tree splits   │                                      │
├──────────────┼───────────────┼──────────────────────────────────────┤
│ XGBoost      │ Same as above │ After engineered dense features      │
│              │               │ (article length, URL count, etc.)    │
├──────────────┼───────────────┼──────────────────────────────────────┤
│ LinearSVC    │ LR preferred  │ Both would work — SVM is a strong    │
│              │ (probabilities│ alternative if probabilities not     │
│              │  needed)      │ needed                               │
├──────────────┼───────────────┼──────────────────────────────────────┤
│ BERT         │ No GPU, overkill│ Production system with GPU infra   │
│              │ for style task │ where semantic understanding matters │
└──────────────┴───────────────┴──────────────────────────────────────┘
```

#### Level 2 — Unsupervised Similarity Search (Sentence Embeddings + ChromaDB)

```
Task: Semantic nearest-neighbor retrieval (NOT classification)
      Input:  article text
      Output: top-5 most semantically similar articles from ChromaDB

This is NOT supervised classification — there are no "wrong" answers.
The embedding model (all-MiniLM-L6-v2) was trained on sentence pairs
to pull semantically similar sentences closer in vector space.

It's used as a retriever in the RAG pipeline:
  article → embed → cosine search → retrieve similar known-labeled articles
                                    → pass as evidence to Gemini
```

#### Level 3 — LLM Reasoning (Gemini 2.5 Flash)

```
Task: Multi-class classification + explanation generation
      Input:  structured prompt (article + evidence + ML label)
      Output: VERDICT: TRUE / FAKE / UNVERIFIED + explanation

This is "classification" in the broadest sense — Gemini is reasoning
over retrieved evidence to produce a final label. But it's not a trained
classifier — it's a general-purpose LLM guided by prompt engineering.
```

#### How the Three Levels Work Together

```
             WRITING STYLE              FACTUAL CONTENT
                  │                           │
                  ▼                           ▼
         TF-IDF features             Dense embeddings (384-dim)
                  │                           │
                  ▼                           ▼
         Logistic Regression         ChromaDB HNSW search
                  │                           │
                  ▼                           ▼
          "Fake News" / "True"    Top-5 similar articles + labels
                  │                           │
                  └──────────┬────────────────┘
                             │
                  + Live NewsAPI articles
                             │
                             ▼
                    Gemini 2.5 Flash
                    (reasoning engine)
                             │
                             ▼
                 VERDICT: TRUE / FAKE / UNVERIFIED
                 + 3–5 sentence explanation
```

The elegance of this architecture is that **each ML technique is used for what it's best at**:
- Logistic Regression → fast, accurate style pattern detection on sparse text
- Sentence Transformers → rich semantic similarity for retrieval
- LLM (Gemini) → multi-step reasoning, evidence synthesis, natural language explanation

---

## 5. System Architecture — Deep Dive

### 5.1 Stage 1: Classical ML Classifier (Style-Based)

**Goal**: Detect fake news based on *how* it is written — not *what* it claims.

**Training pipeline** (`train_model.py`):
```
Fake.csv + True.csv
        ↓
  Label encoding (Fake=0, True=1)
        ↓
  wordopt() text preprocessing
        ↓
  TF-IDF Vectorization (fit on train set only)
        ↓
  Logistic Regression (75/25 train/test split)
        ↓
  Serialize: model.pkl + vectorizer.pkl
```

**Why TF-IDF + Logistic Regression?**
- TF-IDF captures word importance across documents — fake articles often overuse sensational words or have unusual word distributions.
- Logistic Regression is fast, interpretable, and effective on high-dimensional sparse features.
- The combination achieves strong accuracy on the ~45K article dataset without needing a GPU.

**Inference** (in `views.py`):
```python
processed_text = wordopt(user_input)
vectorized_text = vectorization.transform([processed_text])
prediction = LR.predict(vectorized_text)  # 0 = Fake, 1 = True
```

---

### 5.2 Stage 2: RAG Factual Verification

**Goal**: Verify the *factual content* of the article — not just its style.

The RAG pipeline has four steps:

#### Step A — Semantic Search in ChromaDB
- The user's article is embedded using `all-MiniLM-L6-v2`.
- ChromaDB performs an HNSW cosine similarity search against ~45K pre-embedded news articles.
- Returns top-5 matches with a similarity score threshold of 0.3.
- Each retrieved article has a metadata label: `FAKE`, `TRUE`, or `NEWS_CACHE`.

#### Step B — Live NewsAPI Search (Two-Phase)
**Phase 1 — Exact Phrase Search**:
- Extracts named entities (capitalized multi-word sequences) and the first sentence of the article.
- Queries NewsAPI with quoted phrases: `"Joe Biden signs bill"` — finds same-story articles, not just same-topic.

**Phase 2 — Keyword Fallback**:
- If phrase search returns fewer than 4 results, falls back to word-frequency keyword extraction.
- Words 4+ characters long, common stopwords removed, top 6 joined with OR.
- Example: `economy OR inflation OR federal OR market OR growth`

#### Step C — Structured Prompt Engineering
A carefully designed prompt is built with:
- The user's article (first 2000 chars)
- ML prediction label
- Live news results (PRIMARY evidence — labeled with source, date, URL)
- Local DB matches (SECONDARY — pattern/style evidence)
- Explicit verdict rules: TRUE / FAKE / UNVERIFIED
- Response format enforcement: first line must be `VERDICT: TRUE/FAKE/UNVERIFIED`

#### Step D — Gemini Synthesis + Verdict Parsing
- `gemini-2.5-flash` reasons over the full evidence block.
- Response is parsed by regex to extract the structured verdict label.
- Fallback parsing scans the full response body if the first-line format isn't followed.
- An in-memory MD5 cache with 5-minute TTL prevents redundant API calls for identical inputs.

---

### 5.3 End-to-End Flow

```
User submits article (POST /faksubmit/)
            │
            ├──[Stage 1]── wordopt() → TF-IDF → LogisticRegression
            │              → "Fake News" or "True News"
            │
            └──[Stage 2]── Embed with all-MiniLM-L6-v2
                            ├── ChromaDB semantic_search() → top 5 articles
                            ├── NewsAPI phrase search → up to 6 live articles
                            ├── Build Gemini prompt (ML label + all evidence)
                            └── Gemini → parse VERDICT: TRUE / FAKE / UNVERIFIED
                                         → 3–5 sentence explanation

Render result page:
  - ML badge (Fake / True)
  - RAG verdict badge + Gemini explanation
  - Evidence cards (DB matches + live news with URLs)
  - Chat box → follow-up Q&A via run_chat() → Gemini
```

---

## 6. Dataset & Preprocessing

**Datasets**: `Fake.csv` (fake articles, label=0) and `True.csv` (real articles, label=1)
- Combined ~45,000 articles total
- Only the `text` column is used for ML training
- Shuffled with `random_state=42` for reproducibility

**Preprocessing — `wordopt()` function** (applied identically in training AND inference to prevent data leakage):

| Step | Operation | Why |
|---|---|---|
| 1 | `str.lower()` | Case normalization |
| 2 | Remove `[...]` brackets | Eliminate editorial annotations |
| 3 | `\\W` → space | Remove non-word chars while preserving word boundaries |
| 4 | Remove URLs | URLs add noise and don't carry semantic meaning |
| 5 | Strip HTML tags | Handle web-scraped content |
| 6 | Remove punctuation | Reduce vocabulary size |
| 7 | Remove newlines | Normalize whitespace |
| 8 | Remove alphanumeric tokens | Remove codes, dates, reference numbers |

**Critical detail**: The same `wordopt()` function is used in both `train_model.py` and `views.py`. This is essential — if preprocessing differs between training and inference, the vectorizer's vocabulary won't match and predictions will be wrong.

---

## 7. Vector Store & Embeddings

**Building the vector store** (`build_vector_store.py`) — run once:
1. Load both CSVs → combine → shuffle
2. Load `all-MiniLM-L6-v2` embedding model
3. Create ChromaDB collection `news_articles` with cosine HNSW index
4. Batch-embed all articles (batch size 256) and store with metadata
5. Metadata per document: `label` (FAKE/TRUE), `source` (labeled_csv), `title`

**Why `all-MiniLM-L6-v2`?**
- 384-dimensional dense vectors — good balance of speed and quality
- Specifically fine-tuned for semantic sentence similarity
- Runs entirely on CPU (no GPU needed)
- ~80MB model size — practical for local deployment

**ChromaDB HNSW Index (cosine space)**:
- HNSW = Hierarchical Navigable Small World graphs
- Approximate Nearest Neighbor (ANN) search — fast even with 45K+ vectors
- Cosine similarity measures directional similarity (angle between vectors), not magnitude
- Threshold of 0.3 filters out weak matches

**News cache refresh** (`refresh_cache.py`) — scheduled every 6 hours:
- Fetches top headlines from 5 NewsAPI categories (general, business, technology, science, health)
- Embeds up to 100 articles and upserts them into ChromaDB with `source='news_cache'`
- Purges articles older than 7 days
- Keeps the vector store current for breaking news

---

## 8. LLM Integration (Gemini)

**Model**: `gemini-2.5-flash` via `google-genai` SDK

**Prompt design principles**:
- Role priming: "You are a senior fact-checking editor..."
- Clear evidence hierarchy: live news (primary) > local DB (secondary)
- Explicit verdict categories with precise rules to prevent over-classification as FAKE
- Structured output enforcement: first line must follow exact format
- Honest uncertainty: explicitly instructs Gemini not to fabricate evidence

**Verdict rules embedded in the prompt**:
- `TRUE`: live sources confirm key facts (who, what, when, where)
- `FAKE`: live sources actively contradict the article
- `UNVERIFIED`: mixed/insufficient evidence, or partial corroboration only

**Caching strategy**:
- MD5 hash of the full prompt as cache key
- 5-minute TTL (300 seconds) in-memory dict
- Prevents redundant API charges for repeated identical queries

**Chat follow-up** (`run_chat()`):
- Full context passed in every request: original article + ML label + RAG verdict + retrieved evidence + chat history
- Gemini answers user questions grounded in the specific article, not general knowledge

---

## 9. Interview Questions & Answers

---

### 9.1 Core ML & NLP

**Q1: Why did you use TF-IDF instead of word embeddings for the ML classifier?**

TF-IDF works very well for this task because the ML classifier's job is to detect writing *style* patterns, not semantic meaning. Fake news often has distinct vocabulary signatures — sensational words, unusual capitalization patterns, or specific propagandistic phrases — that TF-IDF captures effectively through term frequency statistics. TF-IDF also produces sparse high-dimensional vectors that Logistic Regression handles extremely well. Deep embeddings would add complexity and compute cost without a clear accuracy benefit for style-based classification. The semantic understanding is handled by the RAG layer anyway, which uses proper dense embeddings.

---

**Q2: Why Logistic Regression and not a more complex model like XGBoost or a neural network?**

For high-dimensional sparse TF-IDF features, Logistic Regression is often the best choice. It's fast to train, fast at inference, interpretable, and regularized by default. The feature space after TF-IDF can have tens of thousands of dimensions — Logistic Regression is specifically designed for this scenario. XGBoost doesn't handle sparse high-dimensional data as naturally, and neural networks would require much more data and compute for marginal gains. The real intelligence in this system is in the RAG layer, not the style classifier.

---

**Q3: What does TF-IDF stand for and how does it work?**

TF-IDF stands for Term Frequency–Inverse Document Frequency. For each word in a document:
- **TF (Term Frequency)**: How often the word appears in this document, normalized by document length.
- **IDF (Inverse Document Frequency)**: Log of (total documents / documents containing this word). Words that appear in many documents (like "the", "is") get low IDF scores — they're not informative.

The product `TF × IDF` gives high scores to words that are frequent in this document but rare across the corpus — these are the distinctive, informative words. This is exactly what you want for style-based classification.

---

**Q4: How would you improve the ML model's accuracy?**

Several approaches:
1. **Add more features**: Title text, article length, punctuation density, use of ALL CAPS, presence of emotional words (sentiment features), named entity density.
2. **Use n-grams**: `TfidfVectorizer(ngram_range=(1,2))` captures two-word phrases like "shocking truth" that are common in fake news.
3. **Ensemble**: Combine Logistic Regression with an SVM or Naive Bayes classifier, then use a meta-learner.
4. **Fine-tuned BERT**: Use a BERT-based model fine-tuned on this dataset for much better semantic understanding — though it would be slower at inference.
5. **Better evaluation**: Currently only accuracy is tracked. Adding F1, precision, and recall would give a clearer picture, especially if the dataset is imbalanced.

---

**Q5: The preprocessing removes URLs and numbers. Could that information be useful?**

Yes, absolutely. URLs could be features — fake news often links to obscure or known-fake-news domains. Numbers by themselves add noise, but structured features derived from numbers (e.g., "contains specific statistics", "date mentioned") could help. The current preprocessing is a reasonable baseline, but a production system would extract those signals as separate engineered features rather than just dropping them.

---

**Q6: What is the train/test split and why 75/25?**

75% training, 25% test, with `random_state=42` for reproducibility. The 75/25 split is a standard heuristic that gives the model enough data to learn from while reserving a meaningful held-out set for unbiased evaluation. With ~45K articles, this means ~11K test articles — a very robust evaluation set. There's no validation set for hyperparameter tuning currently, which is a gap if you wanted to do proper model selection.

---

### 9.2 RAG & Vector Databases

**Q7: What is RAG and why did you use it here?**

RAG (Retrieval-Augmented Generation) is a technique where relevant documents are retrieved from an external knowledge base and included in the LLM's prompt as context, rather than relying solely on the LLM's parametric (baked-in) knowledge.

I used it here because:
1. **Recency**: LLMs have training cutoffs. Fake news detection requires knowing what actually happened recently. By retrieving live news articles at inference time, the system can fact-check against current events.
2. **Grounding**: Without retrieved evidence, Gemini might hallucinate facts. The RAG prompt forces Gemini to reason from concrete evidence, not imagination.
3. **Explainability**: The user can see exactly which sources Gemini consulted to reach its verdict, making the decision transparent and trustworthy.

---

**Q8: Why ChromaDB? Why not Pinecone, Weaviate, or FAISS?**

ChromaDB is a local, zero-infrastructure vector database — no API keys, no cloud costs, no network latency. It runs as a persistent client on the local filesystem. For a project that already embeds 45K articles, the last thing needed is another external service dependency. ChromaDB also has a clean Python API and supports metadata filtering. FAISS is pure vector search with no metadata support. Pinecone/Weaviate require cloud accounts. ChromaDB was the right tradeoff for a self-contained local deployment.

---

**Q9: What is HNSW and why does it matter for vector search?**

HNSW (Hierarchical Navigable Small World) is a graph-based Approximate Nearest Neighbor (ANN) algorithm. Instead of computing exact distances to all 45K vectors (which would be O(n) per query), HNSW builds a multi-layer graph where nearby vectors are connected. At query time, it navigates the graph in O(log n) time to find approximate nearest neighbors.

The tradeoff: you get very fast search but results are approximate, not exact. In practice, HNSW finds 95%+ of the true nearest neighbors, which is more than sufficient for a RAG retrieval task where you want semantically similar articles, not mathematically exact matches.

---

**Q10: What is cosine similarity and why use it instead of Euclidean distance?**

Cosine similarity measures the angle between two vectors, ignoring their magnitudes. Two vectors point in the same direction → cosine similarity = 1 (identical). Perpendicular → 0 (unrelated). Opposite → -1.

For text embeddings, cosine similarity is preferred because text vectors can vary greatly in magnitude depending on document length. A short and a long article about the same topic might have very different vector norms. Cosine similarity normalizes away the length effect and measures purely directional similarity — i.e., topical similarity. This is exactly what you want for semantic search.

---

**Q11: Why does the similarity score threshold of 0.3 exist?**

The threshold filters out weak matches. If a retrieved article has cosine similarity below 0.3, it means the article is not meaningfully related to the query — surfacing it as evidence would confuse Gemini and potentially lead to wrong verdicts. 0.3 is a heuristic baseline; in a production system you'd tune this on a validation set by measuring how often retrieved articles are actually relevant to the query topic.

---

**Q12: How does the two-phase NewsAPI search work?**

Phase 1 — Exact Phrase Search:
- The code extracts named entities (sequences of 2+ capitalized words) and the first 8–10 words of the article.
- These phrases are quoted in the NewsAPI query: `"Donald Trump signs executive order"` — this finds articles about the *same story*, not just the same general topic.
- This is the high-precision phase.

Phase 2 — Keyword Fallback:
- If fewer than 4 results came back from phase 1, fall back to word-frequency keyword extraction.
- Filter stopwords, take the 6 most common meaningful words, join with OR.
- This is the high-recall fallback — broader, less precise, but ensures we always get some context.

---

### 9.3 System Design

**Q13: How does the system handle a completely new/breaking news story that's not in the database?**

This is handled gracefully:
1. The ChromaDB semantic search may return low-similarity matches (filtered out by the 0.3 threshold) or return nothing at all.
2. The live NewsAPI search attempts to find real-time coverage of the story.
3. If live news also returns nothing (very breaking story, or very obscure topic), Gemini is prompted with a fallback that explicitly says "NO EVIDENCE FOUND" and instructed to classify as UNVERIFIED rather than guess.

The three-way verdict (TRUE/FAKE/UNVERIFIED) is specifically designed for this — UNVERIFIED is the honest answer when evidence is insufficient.

---

**Q14: Why store the analysis context in Django sessions for the chat feature?**

When a user asks a follow-up question like "Why is this fake?", the system needs:
- The original article
- The ML prediction
- The RAG verdict
- The retrieved evidence articles

Rather than re-running the expensive pipeline (Gemini API call + ChromaDB query + NewsAPI call), the analysis result is stored in the Django session after the first submission. The chat handler retrieves this context from the session and passes it to Gemini for the follow-up answer. Sessions are stored server-side (SQLite) and linked to the user's browser via a session cookie.

---

**Q15: What are the main failure modes of this system?**

1. **ML overconfidence on style**: A well-written fake article may pass the ML classifier. That's why the RAG layer exists.
2. **NewsAPI rate limits / paid tier**: NewsAPI free tier has request limits. High traffic would hit these quickly.
3. **ChromaDB not built**: If `build_vector_store.py` hasn't been run, `is_vector_store_ready()` returns False and the local retrieval is skipped.
4. **Gemini hallucination**: Even with a grounded prompt, Gemini could still confabulate. The UNVERIFIED verdict exists as a safety net.
5. **Stale news cache**: If `refresh_cache.py` isn't scheduled, the cached news articles grow stale. The 7-day TTL mitigates this but doesn't eliminate it.
6. **Missing API keys**: If `.env` is missing `GEMINI_API_KEY` or `NEWS_API_KEY`, the RAG layer degrades gracefully with a clear error message rather than crashing.

---

**Q16: How would you scale this system for production?**

1. **Replace ChromaDB** with a managed vector DB (Pinecone, Weaviate, or pgvector) — ChromaDB local persistent mode doesn't support multi-process/multi-server deployments.
2. **Cache ML inference** — the TF-IDF + LR prediction is deterministic; cache it by article hash.
3. **Move Gemini calls to a task queue** (Celery + Redis) — return results async rather than blocking the HTTP request.
4. **Replace the Gemini in-memory cache** with Redis for cross-process sharing.
5. **Containerize** with Docker — package the model files, ChromaDB, and app together.
6. **Rate limiting** — protect the NewsAPI key with a per-user rate limiter.
7. **Monitoring** — log prediction confidence, verdict distributions, and API failure rates.

---

### 9.4 Deep Technical

**Q17: What is the difference between the ML classifier's job and the RAG layer's job?**

This is the most important architectural decision in the project:

- **ML Classifier (TF-IDF + LR)** = style-based detection. It answers: "Does this article *read like* fake news?" It detects linguistic patterns — sensationalist vocabulary, unusual word distributions, writing style anomalies common in known fake articles. It knows nothing about current events.

- **RAG layer (ChromaDB + NewsAPI + Gemini)** = factual verification. It answers: "Are the *facts* in this article consistent with what reputable sources are reporting?" It checks who, what, when, where against real-world evidence.

The two can disagree — an article can have "real" writing style but fake facts (sophisticated disinformation), or "fake" writing style but true facts (tabloid reporting on real events). The Gemini prompt explicitly handles this: "If the ML prediction disagrees with your factual assessment, explain why."

---

**Q18: Why use `all-MiniLM-L6-v2` for embeddings rather than OpenAI's `text-embedding-ada-002`?**

`all-MiniLM-L6-v2` runs locally — no API calls, no cost, no latency, no data privacy concerns. It produces 384-dimensional vectors which are sufficient for semantic news article similarity. The entire model (~80MB) is downloaded once and loaded in memory as a singleton. OpenAI embeddings would require API calls for every article and every query, adding latency and cost. For 45K articles in `build_vector_store.py`, that would be 45K API calls at $0.0001/1K tokens = still significant, and they couldn't be parallelized easily. The quality difference for this use case is negligible.

---

**Q19: How does the Gemini response parsing work? What happens if Gemini doesn't follow the format?**

The `_parse_rag_verdict()` function has three fallback layers:

1. **Structured regex on first line**: `VERDICT:\s*(TRUE|FAKE|UNVERIFIED)` — this is the happy path, matches the enforced format.
2. **Keyword scan on full response**: Searches for `UNVERIFIED`, `VERDICT: TRUE`, `VERDICT: FAKE` anywhere in the text — handles cases where Gemini adds extra text before the verdict.
3. **Word-boundary regex scan**: `\bUNVERIFIED\b`, `\bTRUE\b`, `\bFAKE\b` — last resort.
4. **Default**: Returns `UNVERIFIED` — conservative default when parsing fails entirely. It's safer to call something unverified than to falsely label something as fake.

---

**Q20: What is the purpose of `random_state=42` in the code?**

`random_state=42` is a seed for the random number generator used in `train_test_split()` and `df.sample()`. Setting a fixed seed ensures **reproducibility** — running the training script twice produces identical train/test splits and shuffled datasets. This is critical for:
- Debugging (same data split = same issues reproducible)
- Comparing model versions (fair comparison needs identical splits)
- Reporting results (others can reproduce your accuracy number)

The value 42 is a convention with no special mathematical significance.

---

### 9.5 Behavioral / Project Experience

**Q21: What was the most challenging part of building this project?**

The hardest part was designing the RAG prompt correctly. Early versions of the prompt caused Gemini to over-classify articles as FAKE whenever live news results were absent (since absence of evidence looks suspicious to an LLM). The fix was to explicitly encode verdict rules in the prompt: distinguish between "live sources contradict the article" (FAKE) vs. "live sources don't cover this specific story" (UNVERIFIED). The `UNVERIFIED` category was actually added mid-project specifically to handle the case where the evidence is genuinely insufficient for a confident binary call.

---

**Q22: How would you evaluate the quality of the RAG verdicts?**

The ML classifier's accuracy is easy to measure with a labeled dataset. The RAG verdicts are harder because they involve Gemini's reasoning, which is non-deterministic. Approaches:
1. **Human evaluation**: Build a ground-truth dataset of 200–300 articles with human-verified TRUE/FAKE/UNVERIFIED labels. Compute precision, recall, and F1 for the full pipeline.
2. **Consistency testing**: Submit the same article multiple times (within the cache TTL so it bypasses the cache). Measure response consistency.
3. **Ablation study**: Compare pipeline with/without live news, with/without ChromaDB to quantify each component's contribution.
4. **Source reliability tracking**: Log which NewsAPI sources are returned and monitor their reliability scores over time.

---

**Q23: If you had to add one feature to improve this system, what would it be?**

Source credibility scoring. Currently, the live NewsAPI results are treated equally regardless of source. A source credibility layer (mapping news domains to reliability scores using a database like Media Bias/Fact Check) would significantly improve verdict quality. A story corroborated by BBC and Reuters should increase confidence more than the same story covered by a single low-credibility blog. This credibility score could be passed into the Gemini prompt as additional metadata per retrieved article.

---

**Q24: How does the system avoid re-running the full pipeline for every chat message?**

Django sessions. After the initial article analysis (`faksubmit` view), the full analysis context — original article, ML prediction, RAG verdict, retrieved articles list, and live news articles — is serialized and stored in the Django session (backed by SQLite). When the user sends a chat message (`chat_submit` view), this context is retrieved from the session and passed directly to `run_chat()`. Only a new Gemini call is made for the chat response, not the entire pipeline. The chat also maintains a conversation history list in the session that grows with each message.

---

**Q25: What would you do differently if you rebuilt this project from scratch?**

1. **Async Django views** (Django async views + `httpx`) for non-blocking NewsAPI and Gemini calls — currently the view blocks for the full pipeline duration.
2. **Proper evaluation metrics** in `train_model.py` — add confusion matrix, precision, recall, F1, and ROC-AUC instead of just accuracy.
3. **Validation set** for hyperparameter tuning (currently no `val` split).
4. **Structured logging** instead of print statements in the scripts.
5. **Environment-based ChromaDB path** — the path is currently hardcoded relative to the script, which causes issues when the app runs from a different working directory.
6. **Fine-tuned BERT** as an alternative or ensemble with the TF-IDF + LR classifier for the style detection stage.
7. **Frontend streaming** for the Gemini response — stream the verdict token-by-token rather than waiting for the full response.

---

*Document generated for interview preparation — Fake News Detection project (Django + TF-IDF + RAG + Gemini)*
