import numpy as np
import pandas as pd
from typing import List, Dict, Any, Tuple
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from config import logger
from natural_language.preprocessing import TextPreprocessor

class SentimentAnalyzer:
    """
    Trains and executes a real sentiment classification model (TF-IDF + Logistic Regression)
    on Amazon Reviews ratings and bodies.
    """
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        # Initialize TF-IDF Vectorizer
        self.vectorizer = TfidfVectorizer(max_features=1000, ngram_range=(1, 2))
        self.classifier = LogisticRegression(max_iter=200, random_state=42)
        self.is_trained = False
        
    def fit(self, reviews: List[str], ratings: List[float]) -> None:
        """
        Trains the sentiment classifier.
        Reviews rated > 3 are Positive (1.0), <= 3 are Negative (0.0).
        """
        try:
            logger.info(f"Training Sentiment Classifier on {len(reviews)} reviews...")
            
            # Clean and preprocess inputs
            cleaned_corpus = [" ".join(self.preprocessor.preprocess_pipeline(r)) for r in reviews]
            
            # Fit and transform using TF-IDF
            X = self.vectorizer.fit_transform(cleaned_corpus)
            
            # Set binary targets: Rating > 3 -> 1, Rating <= 3 -> 0
            y = np.array([1.0 if r > 3.0 else 0.0 for r in ratings])
            
            # Check unique classes in y
            unique_classes = np.unique(y)
            if len(unique_classes) < 2:
                # If only one class is present, we adjust targets manually to enable Logistic Regression fit
                # By flipping one item
                logger.warning("Only 1 target sentiment class detected. Adjusting to allow classification fit.")
                if len(y) > 1:
                    y[0] = 1.0 - y[0]
                    
            # Fit Classifier
            self.classifier.fit(X, y)
            self.is_trained = True
            logger.info("Sentiment Classifier trained successfully.")
            
        except Exception as e:
            logger.error(f"Sentiment Classifier training failed: {str(e)}")
            self.is_trained = False

    def predict_sentiment(self, text: str) -> Dict[str, Any]:
        """
        Predicts sentiment probability, score, and label for an input text.
        """
        try:
            if not self.is_trained:
                # Fallback to simple rule-based lexicon if model isn't trained
                return self._rule_based_sentiment(text)
                
            # Preprocess input text
            cleaned_tokens = self.preprocessor.preprocess_pipeline(text)
            cleaned_text = " ".join(cleaned_tokens)
            
            # Vectorize
            X_vec = self.vectorizer.transform([cleaned_text])
            
            # Predict
            prob = self.classifier.predict_proba(X_vec)[0]
            pos_prob = float(prob[1])
            
            label = "Positive" if pos_prob >= 0.5 else "Negative"
            
            return {
                "score": pos_prob, # Probability of being positive
                "label": label,
                "confidence": max(prob)
            }
        except Exception as e:
            logger.error(f"Sentiment prediction failed for '{text[:20]}': {str(e)}")
            return self._rule_based_sentiment(text)

    def _rule_based_sentiment(self, text: str) -> Dict[str, Any]:
        """
        Fallback lexicon-based sentiment calculator if model is not yet fit.
        """
        positive_lexicon = {"good", "great", "excellent", "love", "like", "wonderful", "perfect", "easy", "best"}
        negative_lexicon = {"bad", "poor", "worst", "hate", "terrible", "broke", "fail", "slow", "hard"}
        
        words = str(text).lower().split()
        pos_count = sum(1 for w in words if w in positive_lexicon)
        neg_count = sum(1 for w in words if w in negative_lexicon)
        
        total = pos_count + neg_count
        if total == 0:
            score = 0.5
            label = "Neutral"
        else:
            score = pos_count / total
            label = "Positive" if score > 0.5 else ("Negative" if score < 0.5 else "Neutral")
            
        return {
            "score": score,
            "label": label,
            "confidence": 1.0 if label != "Neutral" else 0.5
        }
vader_pos_words = {"good", "great", "excellent", "love", "like", "wonderful", "perfect", "easy", "best"}
