
# 🎓 Persian Scientific RAG Chatbot (BSc Thesis)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![ElasticSearch](https://img.shields.io/badge/ElasticSearch-005571?style=for-the-badge&logo=elasticsearch&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

> **Thesis Title:** Retrieval-Augmented Generation for Persian Scientific Documents
> **Degree:** Bachelor of Science in Computer Science

This repository contains the source code for a domain-specific chatbot designed to answer questions based on Persian scientific literature. Unlike standard RAG implementations, this project utilizes **custom-trained Skip-Gram embeddings**, a **hybrid retrieval strategy**, and specialized **Persian text preprocessing**.

## 🏗 System Architecture

The system follows a modular RAG pipeline:

1.  **Preprocessing (Hazm):** Normalization and tokenization of Persian text, including stopword removal and unicode standardization.
2.  **Embeddings (SGNS):** A custom Skip-Gram Negative Sampling model trained on the scientific corpus to capture domain-specific semantic relationships.
3.  **Hybrid Retrieval:**
    * **Layer 1 (Candidate Generation):** Uses Elasticsearch (BM25 + KNN) to fetch relevant documents.
    * **Layer 2 (Re-Ranking):** A weighted scoring system combining BM25, TF-IDF, and Cosine Similarity of document embeddings.
4.  **Generation:** Uses **LangChain** to feed retrieved context into an LLM (via **Ollama**) to generate fluent Persian responses.
5.  **Interface:** A **Streamlit** web application for real-time interaction.

## 📂 Project Structure

```text
BSc Thesis/
├── hazm/                 # Persian NLP resources (stopwords)
├── sgns/                 # Trained embedding models (.pth) and vocab (.pkl)
├── src/
│   ├── rag.ipynb         # Prototyping and experiments
│   ├── utilities.ipynb   # Data indexing and helper scripts
│   └── chatbot/          # Main Application Package
│       ├── app.py                  # Streamlit Frontend
│       ├── config.py               # Configuration (ES creds, Hyperparams)
│       ├── elasticsearch_client.py # ES connection wrapper
│       ├── model.py                # SGNS Model architecture & loaders
│       ├── preprocessor.py         # Hazm-based text cleaning
│       └── retriever.py            # Custom Hybrid Retriever logic
└── tests/                # Unit tests
````

## 🚀 Installation & Setup

### Prerequisites

  * Python 3.8+
  * [Elasticsearch](https://www.elastic.co/) (Running locally or on cloud)
  * [Ollama](https://ollama.ai/) (Running a Persian-capable model, e.g., Llama3 or similar)

### 1\. Clone the Repo

```bash
git clone [https://github.com/Eh-Ho/persian-scientific-chatbot.git](https://github.com/Eh-Ho/persian-scientific-chatbot.git)
cd persian-scientific-chatbot
```

### 2\. Install Dependencies

```bash
pip install -r src/chatbot/requirements.txt
```

### 3\. Configuration

1.  Navigate to `src/chatbot/`.
2.  Create a `config.py` file (you can use `config.example.py` as a template).
3.  Set your Elasticsearch credentials (`ES_HOST`, `ES_PASSWORD`) and model paths.

### 4\. Run the Chatbot

```bash
cd src/chatbot
streamlit run app.py
```

## 🔬 Key Components

### Custom Retriever (`retriever.py`)

The retriever does not rely solely on vector search. It implements a multi-stage logic:

1.  **Query Expansion:** Preprocesses user query using Hazm.
2.  **Vectorization:** Converts query to vector using the custom SGNS model.
3.  **Scoring:** Calculates a final relevance score based on a weighted average of:
      * Elasticsearch Score (BM25)
      * TF-IDF Similarity
      * Semantic Vector Similarity

### Embedding Model (`model.py`)

A PyTorch implementation of the **Skip-Gram with Negative Sampling (SGNS)** architecture, specifically trained to understand the vocabulary of Persian scientific texts.

