
## ML-Based Learning Agent with Semantic Memory using Weaviate

---

## 🔥 Project Overview

This project implements a **Machine Learning based Learning Agent** that can:

* learn new question–answer pairs interactively
* store knowledge permanently in a **vector database (Weaviate)**
* retrieve answers semantically, even if user input changes
* update or delete incorrect learned responses

Unlike rule-based systems, this agent uses **Transformer embeddings** and **semantic similarity search**, making it a true ML-powered memory agent.

---

## 🎯 Key Objectives

The agent was designed to solve these problems:

* Avoid strict rule-based matching (`if-else`, exact text match)

* Generalize across variations like:

  * "What is AI?"
  * "what is ai"
  * "define artificial intelligence"
  * "wht is ai"

* Provide a scalable memory system beyond JSON storage

* Enable correction of wrong learned responses

---

## 🧠 Core Technologies Used

| Component            | Technology                                             |
| -------------------- | ------------------------------------------------------ |
| Embedding Model      | SentenceTransformer (`all-MiniLM-L6-v2`)               |
| Vector Storage       | Weaviate Vector Database                               |
| Similarity Search    | Nearest Neighbor Search (cosine similarity internally) |
| Programming Language | Python                                                 |
| Deployment           | Local Weaviate via Docker                              |

---

## 🏗️ System Architecture

### High-Level Flow

```
User Question
     ↓
Transformer Embedding Model
     ↓
Vector Representation (384-d)
     ↓
Weaviate Vector Database
     ↓
Nearest Neighbor Retrieval
     ↓
Best Matching Answer Returned
```

---

## 📌 Agent Capabilities

### ✅ Semantic Learning

The agent learns meaning rather than exact strings.

Example:

```
Teach: What is AI? → AI is the science of intelligent machines.
Ask: define AI → Agent answers correctly.
```

---

### ✅ Persistent Memory Storage

All learned knowledge is stored permanently in Weaviate.

Even after restarting the program, memory remains.

---

### ✅ Editable Learning (Update & Forget)

The agent supports:

* Updating wrong answers
* Forgetting incorrect memories

Commands:

* `forget <question>`
* update confirmation prompt

---

## ⚙️ Project Setup

---

## 1️⃣ Install Dependencies

```bash
pip install weaviate-client sentence-transformers
```

---

## 2️⃣ Run Weaviate Locally (Docker)

Create a file: `docker-compose.yml`

```yaml
version: "3.4"

services:
  weaviate:
    image: semitechnologies/weaviate:1.25.0
    ports:
      - "8080:8080"
    environment:
      AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED: "true"
      PERSISTENCE_DATA_PATH: "./data"
      DEFAULT_VECTORIZER_MODULE: "none"
    restart: always
```

Start Weaviate:

```bash
docker compose up -d
```

Verify:

```bash
curl http://localhost:8080/v1/meta
```

---

## 🚀 Running the Agent

Run the Python script:

```bash
python main.py
```

---

## 🧪 Example Usage

### Training a New Question

```
You: what is ai?
🤖 I don't know yet.
Teach correct response: AI is the science of intelligent machines.
✅ Learned new memory!
```

---

### Asking Again (Semantic Retrieval)

```
You: define artificial intelligence
🤖 Agent Answer: AI is the science of intelligent machines.
```

---

### Correcting Wrong Memory

```
You: what is ai?
🤖 Agent Answer: no
Is this correct? no
Teach correct response: AI is the science of intelligent machines.

Old Answer: no
Do you want to update it? yes
✅ Updated memory!
```

---

### Forgetting Memory

```
You: forget what is ai
🗑️ Memory deleted!
```

---

## 🧠 Learning Agent Classification

This project implements:

### ✅ ML-Based Semantic Learning Agent

| Feature                 | Present   |
| ----------------------- | --------- |
| Transformer Embeddings  | ✅ Yes     |
| Vector Database Memory  | ✅ Yes     |
| Semantic Generalization | ✅ Yes     |
| Reinforcement Learning  | ❌ Not yet |
| Parameter Fine-tuning   | ❌ Not yet |
| Editable Memory         | ✅ Yes     |

---

## 📌 Key Learnings from This Project

* Difference between rule-based vs ML-based agents
* How embeddings enable semantic understanding
* How vector databases provide scalable agent memory
* How real-world AI agents support correction and forgetting

---

## 🚀 Future Enhancements

Planned upgrades:

* Confidence thresholds for retrieval
* Multiple answer ranking per query
* Integration with LLM generation (RAG)
* Reinforcement learning with reward optimization
* ABIA-style business query learning and tool routing

---

## ⭐ Resume Description (Ready)

> Built an ML-powered Learning Agent using SentenceTransformer embeddings and Weaviate vector database for semantic memory storage and retrieval. Implemented interactive learning, persistent vector-based knowledge, semantic generalization across query variations, and editable memory with update/forget capabilities.

