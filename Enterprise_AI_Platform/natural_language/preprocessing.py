import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk import pos_tag
from typing import List, Tuple
from config import logger

# Initialize resources flag
_NLTK_RESOURCES_DOWNLOADED = False

def ensure_nltk_resources() -> None:
    """
    Downloads NLTK resources programmatically to guarantee zero runtime failures.
    """
    global _NLTK_RESOURCES_DOWNLOADED
    if not _NLTK_RESOURCES_DOWNLOADED:
        resources = ["punkt", "stopwords", "wordnet", "averaged_perceptron_tagger", "maxent_ne_chunker", "words"]
        for res in resources:
            try:
                nltk.download(res, quiet=True)
                logger.info(f"NLTK resource downloaded: {res}")
            except Exception as e:
                logger.error(f"Failed to download NLTK resource '{res}': {str(e)}")
        _NLTK_RESOURCES_DOWNLOADED = True

class TextPreprocessor:
    """
    Handles standard NLP preprocessing actions: tokenization, stopword removal,
    lemmatization, and POS tagging.
    """
    def __init__(self):
        ensure_nltk_resources()
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words("english"))

    def tokenize(self, text: str) -> List[str]:
        """
        Splits text into lowercased alphabetic tokens.
        """
        try:
            tokens = word_tokenize(str(text).lower())
            # Keep only alphanumeric tokens
            return [t for t in tokens if t.isalnum()]
        except Exception as e:
            logger.error(f"Tokenization failed: {str(e)}")
            return str(text).lower().split()

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Filters out common English stopwords from token list.
        """
        try:
            return [t for t in tokens if t not in self.stop_words]
        except Exception as e:
            logger.error(f"Stopword removal failed: {str(e)}")
            return tokens

    def lemmatize(self, tokens: List[str]) -> List[str]:
        """
        Reduces words to their base semantic lemmas.
        """
        try:
            return [self.lemmatizer.lemmatize(t) for t in tokens]
        except Exception as e:
            logger.error(f"Lemmatization failed: {str(e)}")
            return tokens

    def get_pos_tags(self, tokens: List[str]) -> List[Tuple[str, str]]:
        """
        Attaches Part of Speech (POS) tags to tokens.
        """
        try:
            return pos_tag(tokens)
        except Exception as e:
            logger.error(f"POS tagging failed: {str(e)}")
            return [(t, "UNK") for t in tokens]

    def preprocess_pipeline(self, text: str) -> List[str]:
        """
        Executes complete pipeline: tokenize -> remove stopwords -> lemmatize.
        """
        tokens = self.tokenize(text)
        clean_tokens = self.remove_stopwords(tokens)
        lemmatized = self.lemmatize(clean_tokens)
        return lemmatized
