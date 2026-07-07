# LangChain — Complete Interview Preparation (From Scratch)

---

## Table of Contents
1. [What is LangChain?](#1-what-is-langchain)
2. [Core Building Blocks](#2-core-building-blocks)
3. [LLMs & Chat Models](#3-llms--chat-models)
4. [Prompt Templates](#4-prompt-templates)
5. [Chains](#5-chains)
6. [Memory](#6-memory)
7. [Agents & Tools](#7-agents--tools)
8. [RAG with LangChain](#8-rag-with-langchain)
9. [LangChain vs Manual RAG (This Project)](#9-langchain-vs-manual-rag-this-project)
10. [Interview Questions & Answers](#10-interview-questions--answers)

---

## 1. What is LangChain?

LangChain is an **open-source Python (and JavaScript) framework** that provides
ready-made building blocks for building applications powered by Large Language Models.

Instead of writing all the plumbing yourself — managing prompts, chaining LLM calls,
connecting to vector databases, giving the LLM tools to use — LangChain gives you
standardized, composable components that work together.

**One-line analogy:**
> LangChain is to LLM apps what Django is to web apps — a framework that handles
> the boilerplate so you focus on your product logic.

**What problems does it solve?**

| Problem | Without LangChain | With LangChain |
|---|---|---|
| Switching LLMs | Rewrite all API code | Change one line (`llm = ChatOpenAI(...)`) |
| Building RAG | Write retriever, prompt builder, parser manually | `RetrievalQA.from_chain_type(...)` |
| Multi-step pipelines | Manual orchestration | Chain components with `|` operator |
| Memory in chat | Manage history dicts manually | `ConversationBufferMemory()` |
| LLM using tools | Custom function routing logic | `AgentExecutor` handles it |
| Parsing LLM output | Custom regex | `PydanticOutputParser`, `StrOutputParser` |

**Install:**
```bash
pip install langchain langchain-openai langchain-community chromadb
```

---

## 2. Core Building Blocks

LangChain has six core abstractions. Everything else is built from these.

```
┌─────────────────────────────────────────────────────────────┐
│                  LANGCHAIN ARCHITECTURE                     │
│                                                             │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  │
│  │  Models  │  │ Prompts  │  │  Chains  │  │  Memory  │  │
│  │(LLMs,    │  │(Templates│  │(Pipelines│  │(Chat     │  │
│  │ Chat,    │  │ Few-shot, │  │ LCEL,    │  │ history, │  │
│  │ Embed)   │  │ Partial) │  │ Legacy)  │  │ summaries│  │
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘  │
│                                                             │
│  ┌──────────────────────┐   ┌──────────────────────────┐  │
│  │   Agents & Tools     │   │   Retrievers & VectorDBs │  │
│  │ (ReAct, OpenAI fn,   │   │ (ChromaDB, FAISS,        │  │
│  │  custom tools)       │   │  Pinecone, Weaviate)     │  │
│  └──────────────────────┘   └──────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
```

Each component follows a standard interface, so they are swappable and composable.

---

## 3. LLMs & Chat Models

### 3.1 Two types of model interfaces

**LLM** — takes a plain string, returns a plain string:
```python
from langchain_openai import OpenAI

llm = OpenAI(model="gpt-3.5-turbo-instruct", temperature=0)
response = llm.invoke("What is fake news?")
print(response)  # plain string
```

**ChatModel** — takes a list of messages (role + content), returns a message:
```python
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

chat = ChatOpenAI(model="gpt-4o", temperature=0)
messages = [
    SystemMessage(content="You are a fact-checking assistant."),
    HumanMessage(content="Is this article fake?")
]
response = chat.invoke(messages)
print(response.content)  # AIMessage object
```

### 3.2 Message types
| Message Type | Role | Used For |
|---|---|---|
| `SystemMessage` | system | Set the assistant's persona and rules |
| `HumanMessage` | user | The user's input |
| `AIMessage` | assistant | The LLM's previous responses (chat history) |
| `FunctionMessage` | function | Tool/function call results |

### 3.3 Supported LLM providers (plug-and-play)
```python
from langchain_openai import ChatOpenAI          # OpenAI GPT
from langchain_google_genai import ChatGoogleGenerativeAI  # Gemini
from langchain_anthropic import ChatAnthropic    # Claude
from langchain_community.llms import Ollama      # Local models (Llama, Mistral)

# Switching provider = just change this one line
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")
```

This is one of LangChain's biggest selling points — provider independence.

---

## 4. Prompt Templates

### 4.1 Why templates?

Hardcoding prompts as f-strings is messy and not reusable. LangChain's prompt
templates separate the static structure from the dynamic variables.

### 4.2 PromptTemplate (for LLMs)
```python
from langchain_core.prompts import PromptTemplate

template = PromptTemplate(
    input_variables=["article", "verdict"],
    template="""
You are a fact-checking editor.
Article: {article}
ML Verdict: {verdict}
Is this article TRUE or FAKE? Explain in 3 sentences.
"""
)

# Fill in variables
prompt = template.format(article="Biden signs new bill...", verdict="True News")
print(prompt)
```

### 4.3 ChatPromptTemplate (for Chat Models)
```python
from langchain_core.prompts import ChatPromptTemplate

chat_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a senior fact-checking editor for {platform}."),
    ("human", "Article: {article}\nML prediction: {ml_label}\nVerdict?")
])

# Format returns a list of messages
messages = chat_prompt.format_messages(
    platform="NewsVerify",
    article="Breaking: Scientists discover...",
    ml_label="Fake News"
)
```

### 4.4 Few-Shot Prompt Templates
Teach the LLM by example:
```python
from langchain_core.prompts import FewShotPromptTemplate

examples = [
    {"article": "Aliens land in New York!", "label": "FAKE"},
    {"article": "Fed raises interest rates by 0.25%", "label": "TRUE"},
]

example_prompt = PromptTemplate(
    input_variables=["article", "label"],
    template="Article: {article}\nLabel: {label}"
)

few_shot_prompt = FewShotPromptTemplate(
    examples=examples,
    example_prompt=example_prompt,
    suffix="Article: {input}\nLabel:",
    input_variables=["input"]
)
```

### 4.5 Partial Templates
Pre-fill some variables and leave others for later:
```python
partial_prompt = template.partial(verdict="Fake News")
# Later just supply the article
final = partial_prompt.format(article="some article text")
```

---

## 5. Chains

### 5.1 What is a Chain?

A chain is a pipeline of components where the output of one feeds into the next.
This is the core concept of LangChain.

### 5.2 LCEL — LangChain Expression Language (Modern approach)

LCEL uses the `|` pipe operator to compose components. Introduced in LangChain v0.1+
and is now the recommended way to build chains.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

# Define components
prompt = ChatPromptTemplate.from_template("Is this news real or fake? {article}")
llm = ChatOpenAI(model="gpt-4o")
parser = StrOutputParser()

# Build chain with | operator
chain = prompt | llm | parser

# Run it
result = chain.invoke({"article": "Breaking: Scientists clone dinosaur"})
print(result)  # plain string response
```

**Data flow:**
```
{"article": "..."} → prompt → ChatPromptValue → llm → AIMessage → parser → "string"
```

### 5.3 Common Output Parsers

```python
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel

# 1. String parser — extracts .content from AIMessage
parser = StrOutputParser()

# 2. JSON parser — LLM must output valid JSON
parser = JsonOutputParser()

# 3. Pydantic parser — validates and structures the output
class NewsVerdict(BaseModel):
    verdict: str       # TRUE / FAKE / UNVERIFIED
    confidence: float  # 0.0 to 1.0
    reason: str

parser = PydanticOutputParser(pydantic_object=NewsVerdict)
# Automatically adds format instructions to the prompt
```

### 5.4 Sequential Chain (multiple steps)
```python
# Chain 1: Summarize the article
summarize_chain = summarize_prompt | llm | StrOutputParser()

# Chain 2: Classify the summary
classify_chain = classify_prompt | llm | StrOutputParser()

# Combine: article → summarize → classify
full_chain = summarize_chain | classify_chain
```

### 5.5 RunnableParallel (run branches simultaneously)
```python
from langchain_core.runnables import RunnableParallel

parallel_chain = RunnableParallel(
    ml_style=style_chain,       # runs the style classifier
    rag_facts=rag_chain,        # runs the RAG retrieval
)
# Both run concurrently, results merged into a dict
result = parallel_chain.invoke({"article": "..."})
# result = {"ml_style": "Fake News", "rag_facts": "UNVERIFIED"}
```

---

## 6. Memory

### 6.1 Why Memory?

LLMs are stateless — each call is independent. Memory components let LangChain
inject previous conversation turns into the prompt automatically.

### 6.2 Types of Memory

#### ConversationBufferMemory — stores everything
```python
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationChain

memory = ConversationBufferMemory()
conversation = ConversationChain(llm=llm, memory=memory)

conversation.predict(input="Is this article about Biden fake?")
# memory now stores: Human: "Is this..." / AI: "Based on..."

conversation.predict(input="Why did you say that?")
# memory automatically injects full history into the next prompt
```

**What gets injected into the prompt:**
```
Current conversation:
Human: Is this article about Biden fake?
AI: Based on the evidence, this appears to be UNVERIFIED because...
Human: Why did you say that?
AI: [responds here]
```

#### ConversationBufferWindowMemory — keeps last K turns only
```python
from langchain.memory import ConversationBufferWindowMemory

memory = ConversationBufferWindowMemory(k=5)  # only last 5 exchanges
# Prevents context window overflow for long conversations
```

#### ConversationSummaryMemory — summarizes old turns
```python
from langchain.memory import ConversationSummaryMemory

memory = ConversationSummaryMemory(llm=llm)
# As history grows, older turns are summarized by the LLM
# Keeps token count manageable while preserving key context
```

#### ConversationSummaryBufferMemory — hybrid
```python
from langchain.memory import ConversationSummaryBufferMemory

memory = ConversationSummaryBufferMemory(llm=llm, max_token_limit=500)
# Keeps recent turns verbatim + summarizes older ones
# Best balance of recency and token efficiency
```

### 6.3 Memory comparison

| Memory Type | Stores | Token Usage | Best For |
|---|---|---|---|
| `BufferMemory` | Full history verbatim | Grows unbounded | Short conversations |
| `BufferWindowMemory` | Last K turns | Capped | Medium conversations |
| `SummaryMemory` | LLM summary | Small | Long conversations |
| `SummaryBufferMemory` | Recent verbatim + old summary | Moderate | Production chatbots |

### 6.4 How THIS project handles memory (without LangChain)
In our fake news project, memory is managed manually via Django sessions:
```python
# Our approach (manual)
chat_history = request.session.get("chat_history", [])
chat_history.append({"role": "user", "content": user_message})
# passed into the Gemini prompt as a formatted string

# LangChain equivalent would be:
memory = ConversationBufferMemory(return_messages=True)
```

---

## 7. Agents & Tools

### 7.1 What is an Agent?

A chain decides the steps at build time (fixed pipeline).
An **agent** decides the steps at **runtime** — the LLM itself reasons about what
action to take next, executes a tool, observes the result, and repeats until done.

```
User question
     │
     ▼
  [LLM] ← "I need to search the web for this"
     │
     ▼
  [Tool: web_search("Biden signs bill")]
     │
     ▼
  [Observation: "Reuters: Biden signed X on March 5"]
     │
     ▼
  [LLM] ← "Now I have the facts, I can answer"
     │
     ▼
  Final answer to user
```

### 7.2 ReAct Framework (Reasoning + Acting)

The most common agent pattern. The LLM alternates between:
- **Thought**: "I need to verify this date"
- **Action**: call a tool (`search("Biden bill date")`)
- **Observation**: tool returns result
- Repeat until confident → **Final Answer**

```
Thought: The article claims Biden signed a bill on Jan 1st. I should verify.
Action: search
Action Input: "Biden signs infrastructure bill date"
Observation: Reuters reports Biden signed on November 15, 2021.
Thought: The date in the article (Jan 1st) doesn't match Reuters (Nov 15th).
Final Answer: FAKE — the article uses an incorrect date.
```

### 7.3 Creating Tools
```python
from langchain_core.tools import tool

@tool
def search_news(query: str) -> str:
    """Search NewsAPI for recent articles about the given query."""
    # call NewsAPI here
    return f"NewsAPI results for: {query}"

@tool
def check_source_credibility(domain: str) -> str:
    """Check if a news domain is credible using our source database."""
    credibility_db = {"reuters.com": "High", "infowars.com": "Low"}
    return credibility_db.get(domain, "Unknown")
```

### 7.4 Creating an Agent
```python
from langchain.agents import AgentExecutor, create_react_agent
from langchain_core.prompts import PromptTemplate

tools = [search_news, check_source_credibility]
llm = ChatOpenAI(model="gpt-4o")

# ReAct agent
agent = create_react_agent(llm, tools, prompt=react_prompt_template)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

result = agent_executor.invoke({
    "input": "Is this article about Biden fake? 'Biden signed the bill on Jan 1st'"
})
print(result["output"])
```

### 7.5 Built-in Tools
```python
from langchain_community.tools import WikipediaQueryRun, DuckDuckGoSearchRun
from langchain_community.utilities import WikipediaAPIWrapper

wiki_tool = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper())
search_tool = DuckDuckGoSearchRun()
```

### 7.6 Agent types
| Agent Type | How it decides | Best For |
|---|---|---|
| `ReAct` | Thought → Action → Observation loop | General reasoning + tool use |
| `OpenAI Functions` | Uses OpenAI function-calling API | Structured tool use with GPT |
| `OpenAI Tools` | Newer version of above | GPT-4o and newer models |
| `Structured Chat` | Handles multi-input tools | Complex tool signatures |
| `Self-Ask with Search` | Breaks question into sub-questions | Multi-hop research tasks |

---

## 8. RAG with LangChain

This is the most important section for your interviews — RAG is where LangChain
shines and where most interview questions focus.

### 8.1 RAG Pipeline in LangChain — Overview

```
OFFLINE (index once):
  Documents → TextSplitter → Embeddings → VectorStore

ONLINE (query time):
  Question → Retriever → Relevant Docs → Prompt → LLM → Answer
```

### 8.2 Step 1 — Load Documents
```python
from langchain_community.document_loaders import (
    CSVLoader,           # load CSV files
    TextLoader,          # .txt files
    PyPDFLoader,         # PDF files
    WebBaseLoader,       # scrape a URL
    DirectoryLoader,     # load all files in a folder
)

# Load Fake.csv the LangChain way
loader = CSVLoader(file_path="Fake.csv", source_column="text")
documents = loader.load()
# Each document = Document(page_content="...", metadata={"source": "Fake.csv"})
```

### 8.3 Step 2 — Split Documents
```python
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,  # most commonly used
    CharacterTextSplitter,
    TokenTextSplitter,
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,        # max characters per chunk
    chunk_overlap=50,      # overlap to preserve context across chunks
    separators=["\n\n", "\n", ". ", " "]  # tries these split points in order
)

chunks = splitter.split_documents(documents)
# Long articles split into overlapping 500-char chunks
```

**Why split?** LLMs have token limits. A 5000-word article won't fit in a prompt.
Splitting creates manageable, searchable pieces.

**Why overlap?** A sentence at the boundary of two chunks could lose context.
Overlap ensures key information isn't split mid-thought.

### 8.4 Step 3 — Embed & Store in Vector DB
```python
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Use same model as our project — all-MiniLM-L6-v2
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Create vector store from documents (embeds automatically)
vectorstore = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="./chroma_db",
    collection_name="news_articles"
)

# Load existing vector store
vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings,
    collection_name="news_articles"
)
```

**Other supported vector stores:**
```python
from langchain_community.vectorstores import FAISS, Pinecone, Weaviate, Qdrant
# All have the same interface — swap one line to switch
```

### 8.5 Step 4 — Create Retriever
```python
# Basic retriever — top-k similarity search
retriever = vectorstore.as_retriever(
    search_type="similarity",   # or "mmr" (max marginal relevance)
    search_kwargs={"k": 5}      # return top 5 documents
)

# MMR retriever — balances relevance AND diversity (avoids near-duplicate results)
retriever = vectorstore.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 5, "fetch_k": 20, "lambda_mult": 0.5}
)

# Similarity score threshold — only return docs above a score
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"score_threshold": 0.3}  # same as our project's threshold!
)

# Test retrieval
docs = retriever.invoke("Biden signs infrastructure bill")
for doc in docs:
    print(doc.page_content[:200])
    print(doc.metadata)
```

### 8.6 Step 5 — Build RAG Chain (LCEL)
```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

# Format retrieved docs into a string block
def format_docs(docs):
    return "\n\n".join([
        f"[{i+1}] Label: {doc.metadata.get('label','?')}\n{doc.page_content}"
        for i, doc in enumerate(docs)
    ])

# Prompt template
prompt = ChatPromptTemplate.from_template("""
You are a fact-checking editor.

Retrieved evidence:
{context}

Article to verify:
{article}

ML Style prediction: {ml_label}

Is this article TRUE, FAKE, or UNVERIFIED? Explain in 3-5 sentences.
First line must be: VERDICT: TRUE / FAKE / UNVERIFIED
""")

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

# Build the full RAG chain
rag_chain = (
    {
        "context": retriever | format_docs,   # retrieve → format
        "article": RunnablePassthrough(),     # pass input through unchanged
        "ml_label": RunnablePassthrough(),    # pass input through unchanged
    }
    | prompt
    | llm
    | StrOutputParser()
)

# Run it
result = rag_chain.invoke({
    "article": "Breaking: Biden signs new climate bill...",
    "ml_label": "True News"
})
print(result)
```

### 8.7 RetrievalQA Chain (Legacy shortcut)
```python
from langchain.chains import RetrievalQA

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",          # "stuff" = all docs stuffed into one prompt
    retriever=retriever,
    return_source_documents=True
)

result = qa_chain.invoke({"query": "Is this article about Biden true?"})
print(result["result"])           # LLM answer
print(result["source_documents"]) # retrieved docs used
```

**chain_type options:**
| Type | How it handles many docs | Use When |
|---|---|---|
| `stuff` | All docs in one prompt | Few short docs, big context window |
| `map_reduce` | Summarize each doc, then combine | Many long docs |
| `refine` | Iteratively refine answer with each doc | Need highest accuracy |
| `map_rerank` | Score each doc separately, use highest | When one doc has the answer |

### 8.8 Conversational RAG (with memory)
```python
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True,
    output_key="answer"
)

conv_rag_chain = ConversationalRetrievalChain.from_llm(
    llm=llm,
    retriever=retriever,
    memory=memory,
    return_source_documents=True
)

# First question
r1 = conv_rag_chain.invoke({"question": "Is this article about climate change fake?"})
# Follow-up — memory auto-injects previous exchange
r2 = conv_rag_chain.invoke({"question": "Why do you say that?"})
```

---

## 9. LangChain vs Manual RAG (This Project)

We did NOT use LangChain. The RAG pipeline was hand-built using the raw libraries
directly. Here is a side-by-side comparison — knowing this helps you answer
"why didn't you use LangChain?" confidently in interviews.

### 9.1 Component-by-component comparison

| Component | Our Project (Manual) | LangChain Equivalent |
|---|---|---|
| Embedding model | `SentenceTransformer("all-MiniLM-L6-v2")` | `HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")` |
| Vector store | `chromadb.PersistentClient(path=...)` | `Chroma(persist_directory=..., embedding_function=...)` |
| Semantic search | `collection.query(query_embeddings=..., n_results=5)` | `retriever.invoke(query)` |
| Prompt building | f-string / manual string concatenation | `ChatPromptTemplate.from_messages([...])` |
| LLM call | `client.models.generate_content(model=..., contents=prompt)` | `llm.invoke(messages)` |
| Response parsing | Custom regex `_parse_rag_verdict()` | `StrOutputParser()` or `PydanticOutputParser()` |
| Chat memory | Django sessions (manual dict management) | `ConversationBufferMemory()` |
| Full pipeline | Custom `run_rag_pipeline()` function | `rag_chain = retriever | prompt | llm | parser` |

### 9.2 Why we chose manual over LangChain

**Honest interview answer:**
> "LangChain is a great framework and would have reduced boilerplate significantly.
> We chose to build manually because it gives us full control over every step —
> especially the two-phase NewsAPI search logic and the evidence prioritization in
> the prompt, which are custom business logic that LangChain's standard chains don't
> support out of the box. Building manually also means fewer abstraction layers,
> making debugging easier and performance more predictable."

**The real tradeoffs:**

| Factor | Manual (Our Approach) | LangChain |
|---|---|---|
| Control | Full control over every line | Abstracted — harder to debug |
| Boilerplate | More code to write | Much less code |
| Custom logic | Easy to implement anything | May need to subclass/override |
| Debugging | Straightforward stack traces | Abstraction layers hide errors |
| Switching LLMs | Requires code changes | Change one line |
| Learning curve | Need to know each library | One unified API |
| Production maturity | Stable (raw SDKs) | LangChain API changes frequently |

### 9.3 How this project WOULD look with LangChain

```python
# The entire RAG pipeline in ~20 lines with LangChain

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Load existing vector store (built by build_vector_store.py)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = Chroma(persist_directory="./chroma_db", embedding_function=embeddings)
retriever = vectorstore.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k": 5, "score_threshold": 0.3}
)

prompt = ChatPromptTemplate.from_template("""
You are a fact-checking editor.
Evidence: {context}
Article: {article}
ML Prediction: {ml_label}
First line: VERDICT: TRUE / FAKE / UNVERIFIED. Then explain.
""")

llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash")

rag_chain = (
    {"context": retriever | (lambda docs: "\n".join(d.page_content for d in docs)),
     "article": RunnablePassthrough(),
     "ml_label": RunnablePassthrough()}
    | prompt | llm | StrOutputParser()
)

# vs our manual run_rag_pipeline() which is ~150 lines
# Trade-off: 20 lines but loses the two-phase NewsAPI search custom logic
```

---

## 10. Interview Questions & Answers

---

### Q1: What is LangChain and why would you use it?

LangChain is a Python framework for building LLM-powered applications. It provides
standardized, composable components — prompt templates, LLM wrappers, retrievers,
memory, and agents — so you don't have to write the plumbing from scratch.

You'd use it when you need to:
- Switch between LLM providers without rewriting code
- Build RAG pipelines quickly
- Add conversation memory to a chatbot
- Create agents that can use tools dynamically
- Chain multiple LLM calls into a pipeline

---

### Q2: What is LCEL (LangChain Expression Language)?

LCEL is LangChain's modern way to compose pipelines using the `|` pipe operator.
Each component (prompt, LLM, parser, retriever) implements a `Runnable` interface
with `.invoke()`, `.stream()`, and `.batch()` methods, making them composable:

```python
chain = prompt | llm | parser
result = chain.invoke({"input": "..."})
```

Benefits: easy to read, supports streaming, parallel execution, async, and retries.

---

### Q3: What is the difference between a Chain and an Agent?

- **Chain**: Fixed pipeline. You define the steps at build time. Each run follows
  the same sequence. Predictable but inflexible.

- **Agent**: Dynamic pipeline. The LLM decides at runtime which tool to call next,
  based on the intermediate results. Flexible but unpredictable and harder to debug.

Use chains when you know the steps in advance. Use agents when the steps depend on
what the LLM discovers during execution (research tasks, multi-hop questions).

---

### Q4: What is a Retriever in LangChain?

A retriever is any object with a `.invoke(query)` method that returns a list of
`Document` objects. The most common retriever is `vectorstore.as_retriever()` which
does semantic similarity search in a vector DB. But any data source can be a
retriever — a SQL database, a web search API, an in-memory list.

```python
retriever = vectorstore.as_retriever(search_kwargs={"k": 5})
docs = retriever.invoke("Biden signs climate bill")
```

---

### Q5: What is the difference between `similarity` and `mmr` search in a retriever?

- **Similarity**: Returns the top-K most similar documents, ranked by cosine score.
  Problem: the top 5 results may all be nearly identical — different chunks of the
  same article.

- **MMR (Maximal Marginal Relevance)**: Balances relevance AND diversity. After
  picking the most relevant doc, the next pick is the one that is relevant to the
  query AND most different from already-picked docs. Avoids redundant results.

In fake news detection, MMR would help fetch evidence from diverse sources rather
than multiple chunks of the same article.

---

### Q6: What are the different memory types and when would you use each?

- `ConversationBufferMemory`: Stores full verbatim history. Simple but grows
  without limit. Use for short conversations or small context windows.

- `ConversationBufferWindowMemory(k=N)`: Keeps only the last N turns. Caps token
  usage. Use for medium-length conversations where only recent context matters.

- `ConversationSummaryMemory`: Summarizes older turns with the LLM. Good for long
  conversations but adds LLM cost per summarization step.

- `ConversationSummaryBufferMemory`: Hybrid — keeps recent turns verbatim, summarizes
  older ones. Best for production chatbots that can have long sessions.

---

### Q7: What is a Document in LangChain?

A `Document` is LangChain's standard data container:

```python
from langchain_core.documents import Document

doc = Document(
    page_content="Biden signed the Inflation Reduction Act on August 16, 2022.",
    metadata={"source": "reuters.com", "label": "TRUE", "date": "2022-08-16"}
)
```

`page_content` is the text the LLM will read. `metadata` is structured data about
the document — used for filtering, display, and source attribution.

---

### Q8: What is `RunnablePassthrough`?

`RunnablePassthrough` is a no-op component that passes its input through unchanged.
Used when building chains with multiple input keys:

```python
chain = (
    {
        "context": retriever | format_docs,  # retriever processes the input
        "question": RunnablePassthrough(),   # question passes through as-is
    }
    | prompt | llm | parser
)
```

Without `RunnablePassthrough`, the question would be lost after the retrieval step.

---

### Q9: What is the difference between `stuff`, `map_reduce`, and `refine` chain types?

- **stuff**: All retrieved documents are "stuffed" into one prompt. Simple and fast
  but fails if documents exceed the context window.

- **map_reduce**: Each document is summarized separately ("map"), then all summaries
  are combined for a final answer ("reduce"). Handles many long docs but two LLM
  calls per doc = expensive.

- **refine**: Starts with the first doc, generates an answer, then iteratively
  refines it with each additional doc. Most thorough but slowest.

- **map_rerank**: Scores the relevance of each doc's answer separately and picks the
  highest-scored one. Good when a single doc has the definitive answer.

---

### Q10: How would you add streaming to a LangChain chain?

```python
# Instead of .invoke(), use .stream()
for chunk in chain.stream({"article": "Breaking news: ..."}):
    print(chunk, end="", flush=True)
```

LCEL chains support streaming natively — each token is yielded as it arrives from
the LLM. This is how ChatGPT shows responses word-by-word. Our fake news project
currently waits for the full Gemini response — adding streaming would improve UX.

---

### Q11: What is a TextSplitter and why is chunking important?

A TextSplitter divides large documents into smaller chunks before embedding. This is
important because:

1. LLMs have token limits — you can't fit a 10,000-word document in a prompt.
2. Smaller chunks produce more precise embeddings — embedding an entire article
   gives one blurry vector; embedding a single paragraph gives a sharper, more
   searchable vector.
3. Retrieval is more targeted — you retrieve the specific paragraph that's relevant,
   not the whole document.

`RecursiveCharacterTextSplitter` is the recommended default — it tries to split on
paragraph breaks (`\n\n`) first, then sentences, then words, preserving natural
language boundaries.

---

### Q12: If you rebuilt this fake news project using LangChain, what would the architecture look like?

```
Data Ingestion (one-time):
  CSVLoader("Fake.csv") + CSVLoader("True.csv")
      → RecursiveCharacterTextSplitter(chunk_size=500)
      → HuggingFaceEmbeddings("all-MiniLM-L6-v2")
      → Chroma.from_documents(persist_directory="./chroma_db")

Inference pipeline:
  User article
      → retriever (Chroma, similarity_score_threshold=0.3, k=5)
      → format_docs()
      → ChatPromptTemplate (article + context + ml_label)
      → ChatGoogleGenerativeAI("gemini-2.5-flash")
      → PydanticOutputParser(NewsVerdict)  ← structured TRUE/FAKE/UNVERIFIED

Chat feature:
  ConversationalRetrievalChain(llm, retriever, ConversationBufferMemory)
```

What we'd lose vs our current manual implementation:
- The two-phase NewsAPI exact-phrase + keyword fallback search
- The evidence prioritization (live news PRIMARY, DB secondary) in the prompt
- The custom Gemini response cache with MD5 keys

These would need custom `Runnable` subclasses or tool-based agents to replicate.

---

### Q13: What is LangSmith?

LangSmith is LangChain's observability and debugging platform. It traces every step
of a chain or agent execution — what prompt was sent, what the LLM returned, how
long each step took, and what the token cost was. Very useful in production to debug
why an agent took the wrong path or why a RAG pipeline returned irrelevant docs.

```python
import os
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = "your_langsmith_key"
# Now every chain.invoke() call is automatically traced in LangSmith dashboard
```

---

### Q14: What is the difference between LangChain and LlamaIndex?

Both are frameworks for building LLM applications but with different emphases:

| | LangChain | LlamaIndex |
|---|---|---|
| Focus | General LLM orchestration (chains, agents, memory) | Specialized in data indexing and RAG |
| RAG | Good — but general purpose | Excellent — purpose-built for RAG over documents |
| Agents | Very strong | Basic |
| Learning curve | Higher (many concepts) | Lower for RAG-only projects |
| Use when | Building agents, complex multi-step pipelines | Pure RAG over large document collections |

For this fake news project, LlamaIndex would also be a natural fit specifically for
the vector store and retrieval parts, while LangChain would be better for the full
pipeline including agents and memory.

---

*Document prepared for interview preparation — LangChain framework from scratch*
*Fake News Detection project context: we used manual RAG (chromadb + sentence-transformers + google-genai directly) — NOT LangChain*
