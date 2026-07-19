import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import Word2Vec
from scipy.sparse import lil_matrix
from sklearn.decomposition import TruncatedSVD
from config import logger
from natural_language.preprocessing import TextPreprocessor
import difflib
import streamlit as st

class EmbeddingWorkspace:
    """
    Manages vector representations (TF-IDF, Word2Vec, and SVD GloVe-Alternative)
    for text datasets.
    """
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.tfidf_vectorizer = TfidfVectorizer(max_features=500)
        self.w2v_model: Word2Vec = None
        self.glove_alt_vectors: Dict[str, np.ndarray] = {}
        
    def fit_tfidf(self, corpus: List[str]) -> np.ndarray:
        """
        Fits a standard TF-IDF representation on the reviews text.
        """
        try:
            logger.info("Fitting TF-IDF Vectorizer on text corpus.")
            return self.tfidf_vectorizer.fit_transform(corpus).toarray()
        except Exception as e:
            logger.error(f"TF-IDF fit failed: {str(e)}")
            return np.zeros((len(corpus), 1))

    def fit_word2vec(self, tokenized_corpus: List[List[str]]) -> None:
        """
        Trains a local Word2Vec model on the tokenized reviews corpus.
        """
        try:
            logger.info("Training local Word2Vec representation using gensim.")
            # Set vector size to 100 dimensions
            self.w2v_model = Word2Vec(
                sentences=tokenized_corpus,
                vector_size=100,
                window=5,
                min_count=1,
                workers=2,
                epochs=10
            )
        except Exception as e:
            logger.error(f"Word2Vec training failed: {str(e)}")

    def fit_glove_alternative(self, tokenized_corpus: List[List[str]], sample_size: int = 10000, min_count: int = 2, vector_dim: int = 100) -> None:
        """Fit GloVe‑Alternative embeddings using SVD on a sampled co‑occurrence matrix.

        Parameters
        ----------
        tokenized_corpus: List of token lists per document.
        sample_size: Maximum number of documents to use (default 10,000).
        min_count: Minimum token frequency to retain in the vocab (default 2).
        vector_dim: Desired embedding dimensionality (default 100).
        """
        try:
            logger.info(
                "Fitting SVD Co-occurrence representation (GloVe alternative) with sample_size=%d, min_count=%d.",
                sample_size,
                min_count,
            )

            # Subsample corpus for performance
            if len(tokenized_corpus) > sample_size:
                import random
                tokenized_corpus = random.sample(tokenized_corpus, sample_size)

            # Count token frequencies and filter low‑frequency tokens
            from collections import Counter
            token_counter = Counter(tok for doc in tokenized_corpus for tok in doc)
            filtered_corpus = []
            for doc in tokenized_corpus:
                filtered_doc = [tok for tok in doc if token_counter[tok] >= min_count]
                if filtered_doc:
                    filtered_corpus.append(filtered_doc)

            # Build vocabulary from filtered tokens
            vocab = sorted(set(w for doc in filtered_corpus for w in doc))
            if not vocab:
                logger.warning("Vocabulary empty after min_count filtering.")
                return
            word_to_id = {word: i for i, word in enumerate(vocab)}
            vocab_size = len(vocab)

            # Build sparse co‑occurrence matrix
            co_occurrence = lil_matrix((vocab_size, vocab_size), dtype=np.float32)
            window_size = 5
            for doc in filtered_corpus:
                for idx, word in enumerate(doc):
                    w_id = word_to_id[word]
                    start = max(0, idx - window_size)
                    end = min(len(doc), idx + window_size + 1)
                    for context_idx in range(start, end):
                        if context_idx != idx:
                            c_word = doc[context_idx]
                            c_id = word_to_id[c_word]
                            co_occurrence[w_id, c_id] += 1.0

            # Convert to CSR matrix for efficient operations
            co_occurrence = co_occurrence.tocsr()
            # Log‑transform to dampen high frequencies
            co_occurrence.data = np.log1p(co_occurrence.data)

            # Factorize using Truncated SVD
            n_components = min(vector_dim, vocab_size - 1)
            if n_components <= 0:
                n_components = 1
            svd = TruncatedSVD(n_components=n_components, random_state=42)
            vectors = svd.fit_transform(co_occurrence.tocsr())

            # Store resulting vectors
            self.glove_alt_vectors = {word: vectors[i] for word, i in word_to_id.items()}
            # Store vocab size for UI metrics
            self._glove_vocab_size = len(self.glove_alt_vectors)
            logger.info(
                "SVD Co-occurrence embeddings (GloVe alternative) created for %d words (sampled %d docs).",
                vocab_size,
                len(filtered_corpus),
            )
        except Exception as e:
            logger.error("SVD co-occurrence factorization failed: %s", str(e))

    def get_word_vector(self, word: str, method: str = "word2vec") -> np.ndarray:
        """
        Fetches the dense vector representation of a word.
        """
        word = word.lower().strip()
        if method == "word2vec":
            if self.w2v_model and word in self.w2v_model.wv:
                return self.w2v_model.wv[word]
            return np.zeros(100)
        else: # glove
            if word in self.glove_alt_vectors:
                return self.glove_alt_vectors[word]
            return np.zeros(100)
            
    def get_most_similar(self, word: str, top_n: int = 5, method: str = "word2vec") -> List[Tuple[str, float]]:
        """
        Finds the top N most semantically similar words using cosine similarity.
        """
        word = word.lower().strip()
        try:
            if method == "word2vec":
                if self.w2v_model and word in self.w2v_model.wv:
                    return self.w2v_model.wv.most_similar(word, topn=top_n)
                return []
            else: # glove
                if word not in self.glove_alt_vectors:
                    return []
                v_target = self.glove_alt_vectors[word]
                norms_target = np.linalg.norm(v_target)
                if norms_target == 0.0:
                    return []
                
                similarities = []
                for w_key, v_key in self.glove_alt_vectors.items():
                    if w_key == word:
                        continue
                    norms_key = np.linalg.norm(v_key)
                    if norms_key == 0.0:
                        continue
                    cos_sim = np.dot(v_target, v_key) / (norms_target * norms_key)
                    similarities.append((w_key, float(cos_sim)))
                    
                similarities.sort(key=lambda x: x[1], reverse=True)
                return similarities[:top_n]
        except Exception as e:
            logger.error(f"Similarity search failed for '{word}' via {method}: {str(e)}")
            return []

    def get_oov_suggestions(self, word: str, n: int = 3) -> List[str]:
        """Return up to n close matches for an out‑of‑vocabulary word using difflib.
        """
        vocab = list(self.glove_alt_vectors.keys()) if self.glove_alt_vectors else []
        suggestions = difflib.get_close_matches(word.lower(), vocab, n=n, cutoff=0.6)
        return suggestions
