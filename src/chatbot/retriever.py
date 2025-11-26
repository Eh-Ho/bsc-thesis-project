import numpy as np
from typing import List, Dict, Any
from langchain.schema import BaseRetriever
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pydantic import PrivateAttr
from preprocessor import HazmPreprocessor
import torch 

class CustomRetriever(BaseRetriever):
    es_client: Any = PrivateAttr()
    model: Any = PrivateAttr()
    vocab_to_idx: Dict[str, int] = PrivateAttr()
    config: Any = PrivateAttr()
    preprocessor: Any = PrivateAttr()
    embedding_cache: Dict[str, np.ndarray] = PrivateAttr(default_factory=dict)

    def __init__(self, es_client, model, vocab_to_idx, config):
        """Initialize the custom retriever with necessary components."""
        super().__init__()  # Initialize BaseRetriever

        self.es_client = es_client
        self.model = model
        self.vocab_to_idx = vocab_to_idx
        self.config = config
        self.preprocessor = HazmPreprocessor(config.STOP_WORDS_FILE_PATH)
        self.embedding_cache = {}

    def preprocess_query(self, query: str) -> List[str]:
        try:
            normalized_text = self.preprocessor.normalize_text(query)
            tokens = self.preprocessor.tokenize_text(normalized_text)
            return tokens
        except Exception as e:
            print(f"Error preprocessing query: {e}")
            return []


    def get_word_embedding(self, word: str) -> np.ndarray:
        """
        Retrieve the embedding for a given word, using caching to optimize performance.
        """
        if word in self.embedding_cache:
            return self.embedding_cache[word]
        idx = self.vocab_to_idx.get(word)
        if idx is not None:
            with torch.no_grad():
                embedding = self.model.input_embeddings.weight[idx].cpu().numpy()
            self.embedding_cache[word] = embedding
            return embedding
        else:
            return np.zeros(self.config.EMBEDDING_DIM)

    def document_vector(self, tokens: List[str]) -> np.ndarray:
        """
        Compute the document vector by averaging the embeddings of its tokens.
        """
        embeddings = [self.get_word_embedding(word) for word in tokens if word in self.vocab_to_idx]
        if embeddings:
            embeddings_matrix = np.vstack(embeddings)
            doc_vector = np.mean(embeddings_matrix, axis=0)
            return doc_vector
        else:
            return np.zeros(self.config.EMBEDDING_DIM)  # Return zero vector if no valid embeddings

    def compute_scores(self, documents, query_tokens, query_embedding):
        """Compute and combine scores from BM25, TF-IDF, and cosine similarity."""
        # BM25 scores
        tokenized_corpus = [doc['Tokens'] for doc in documents]
        bm25 = BM25Okapi(tokenized_corpus)
        bm25_scores = bm25.get_scores(query_tokens)

        # TF-IDF scores
        tfidf_vectorizer = TfidfVectorizer()
        corpus_texts = [' '.join(doc['Tokens']) for doc in documents]
        tfidf_matrix = tfidf_vectorizer.fit_transform(corpus_texts)
        query_tfidf = tfidf_vectorizer.transform([' '.join(query_tokens)])
        tfidf_scores = cosine_similarity(query_tfidf, tfidf_matrix).flatten()

        # Cosine similarity scores
        doc_embeddings = np.array([doc['Embedding'] for doc in documents])
        cosine_scores = cosine_similarity([query_embedding], doc_embeddings).flatten()

        # Normalize scores
        bm25_scores = bm25_scores / np.max(bm25_scores) if np.max(bm25_scores) > 0 else bm25_scores
        tfidf_scores = tfidf_scores / np.max(tfidf_scores) if np.max(tfidf_scores) > 0 else tfidf_scores
        cosine_scores = cosine_scores / np.max(cosine_scores) if np.max(cosine_scores) > 0 else cosine_scores

        # Combine scores with weights
        for idx, doc in enumerate(documents):
            doc['final_score'] = (
                self.config.WEIGHTS['bm25'] * bm25_scores[idx] +
                self.config.WEIGHTS['tfidf'] * tfidf_scores[idx] +
                self.config.WEIGHTS['cosine'] * cosine_scores[idx]
            )
        return documents

    def retrieve(self, query: str) -> List[str]:
        print(f"Query: {query}")

        # Preprocess the query
        query_tokens = self.preprocess_query(query)
        query_embedding = self.document_vector(query_tokens)

        # First layer retrieval using hybrid_search
        retrieving_documents = self.es_client.hybrid_search(
            index_name=self.config.INDEX_NAME,
            query=query,
            query_embedding=query_embedding,
            size=self.config.FIRST_LAYER_BM25,
            k=self.config.FIRST_LAYER_KNN,
            num_candidates=self.config.FIRST_LAYER_KNN_CANDIDATES
        )

        # Second layer re-ranking
        ranked_documents = self.compute_scores(retrieving_documents, query_tokens, query_embedding)
        ranked_documents = sorted(ranked_documents, key=lambda x: x['final_score'], reverse=True)

        # Return top-k documents
        return [doc['Doc_Content'] for doc in ranked_documents[:self.config.TOP_K]]

    def get_relevant_documents(self, query):
        """Interface method for BaseRetriever."""
        return self.retrieve(query)
