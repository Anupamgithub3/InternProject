from django.shortcuts import render
from django.contrib import messages
import re
import string
import pickle
import os

from . import rag_engine

# ---------------------------------------------------------------------------
# Load ML model and vectorizer (style-based classifier)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
vectorizer_path = os.path.join(BASE_DIR, "mainapp", "vectorizer.pkl")
model_path = os.path.join(BASE_DIR, "mainapp", "model.pkl")

with open(vectorizer_path, "rb") as f:
    vectorization = pickle.load(f)

with open(model_path, "rb") as f:
    LR = pickle.load(f)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def wordopt(text):
    """Preprocess text — same as train_model.py for ML classifier."""
    text = text.lower()
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"\\W", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>+", "", text)
    text = re.sub(r"[%s]" % re.escape(string.punctuation), "", text)
    text = re.sub(r"\n", "", text)
    text = re.sub(r"\w*\d\w*", "", text)
    return text


def output_lable(n):
    if n == 0:
        return "Fake News"
    elif n == 1:
        return "True News"
    return "Unknown"


# ---------------------------------------------------------------------------
# Views
# ---------------------------------------------------------------------------

def index(request):
    return render(request, "frontend/index.html")


def fake(request):
    return render(request, "frontend/fake.html")


def faksubmit(request):
    """Handle article submission: ML classification → RAG verification."""
    textarea = request.POST.get("textarea", "")
    listdata = []

    if not textarea:
        return render(request, "frontend/fake.html")

    # ---- Step 1: ML Style-Based Classification ----
    processed_text = wordopt(textarea)
    vectorized_text = vectorization.transform([processed_text])
    prediction = LR.predict(vectorized_text)
    result = output_lable(prediction[0])
    listdata.append(result)

    # ---- Step 2: RAG Factual Verification ----
    rag_result = rag_engine.run_rag_pipeline(
        user_article=textarea,
        ml_prediction=result,
    )

    rag_explanation = rag_result["rag_verdict"]
    rag_label = rag_result["rag_label"]
    retrieved_articles = rag_result["retrieved_articles"]
    vector_store_used = rag_result["vector_store_used"]
    live_news_articles = rag_result["live_news_articles"]
    live_search_used = rag_result["live_search_used"]

    # ---- Step 3: Build context ----
    context = {
        "textarea": textarea,
        "listdata": listdata,
        "rag_explanation": rag_explanation,
        "rag_label": rag_label,
        "retrieved_articles": retrieved_articles,
        "vector_store_used": vector_store_used,
        "live_news_articles": live_news_articles,
        "live_search_used": live_search_used,
    }

    # Store in session for chat follow-up
    request.session["analysis_context"] = context
    request.session["chat_history"] = []

    messages.success(request, f"Your Result is: {result}")
    return render(
        request,
        "frontend/fake.html",
        {"context": context, "chat_history": []},
    )


def chat_submit(request):
    """Handle follow-up chat questions about the analysis."""
    if request.method != "POST":
        return render(request, "frontend/fake.html")

    user_message = request.POST.get("user_message", "")
    context = request.session.get("analysis_context")
    chat_history = request.session.get("chat_history", [])

    if not context or not user_message:
        return render(
            request,
            "frontend/fake.html",
            {"context": context, "chat_history": chat_history},
        )

    # Add user message to history
    chat_history.append({"role": "user", "content": user_message})

    # Use the RAG engine for chat
    ai_response = rag_engine.run_chat(
        user_question=user_message,
        original_article=context.get("textarea", ""),
        ml_prediction=context.get("listdata", [""])[0],
        rag_verdict=context.get("rag_explanation", ""),
        retrieved_articles=context.get("retrieved_articles", []),
        chat_history=chat_history,
    )

    chat_history.append({"role": "assistant", "content": ai_response})
    request.session["chat_history"] = chat_history

    return render(
        request,
        "frontend/fake.html",
        {"context": context, "chat_history": chat_history},
    )