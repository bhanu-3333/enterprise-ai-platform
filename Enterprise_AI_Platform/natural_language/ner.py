import nltk
from nltk import ne_chunk
from typing import List, Dict, Tuple
from config import logger
from natural_language.preprocessing import ensure_nltk_resources

class NamedEntityRecognizer:
    """
    Named Entity Recognition (NER) wrapper using NLTK's chunker.
    Extracts Persons, Organizations, and Locations from review texts.
    """
    def __init__(self):
        ensure_nltk_resources()
        
    def extract_entities(self, text: str) -> List[Dict[str, str]]:
        """
        Parses text and extracts named entities.
        
        Args:
            text: Input string review.
            
        Returns:
            List of dictionaries containing 'entity' (word) and 'label' (type).
        """
        try:
            tokens = nltk.word_tokenize(text)
            pos_tags = nltk.pos_tag(tokens)
            chunks = ne_chunk(pos_tags)
            
            entities: List[Dict[str, str]] = []
            
            for chunk in chunks:
                if hasattr(chunk, 'label'):
                    # Chunk is an entity node
                    entity_name = " ".join([c[0] for c in chunk])
                    entity_label = chunk.label()
                    
                    # Normalize labels
                    if entity_label == "GPE":
                        label = "LOCATION"
                    elif entity_label == "ORGANIZATION":
                        label = "ORGANIZATION"
                    elif entity_label == "PERSON":
                        label = "PERSON"
                    else:
                        label = entity_label
                        
                    entities.append({
                        "entity": entity_name,
                        "label": label
                    })
                    
            return entities
        except Exception as e:
            logger.error(f"NER extraction failed: {str(e)}")
            # Return simple heuristic-based fallback
            return self._heuristic_ner_fallback(text)

    def _heuristic_ner_fallback(self, text: str) -> List[Dict[str, str]]:
        """
        Fallback keyword matching for common entities when NLTK chunker fails.
        """
        entities = []
        # Look for capitalized words as potential entities
        words = text.split()
        for w in words:
            clean_w = w.strip(".,!?:;\"'()[]{}")
            if clean_w and clean_w[0].isupper() and len(clean_w) > 1:
                # Basic heuristics
                if clean_w in {"Amazon", "Google", "Apple", "Microsoft", "Samsung"}:
                    entities.append({"entity": clean_w, "label": "ORGANIZATION"})
                elif clean_w in {"US", "USA", "London", "China", "India", "California", "New York"}:
                    entities.append({"entity": clean_w, "label": "LOCATION"})
                elif clean_w not in {"The", "A", "An", "And", "But", "Or", "If", "For", "With", "This", "It", "They"}:
                    entities.append({"entity": clean_w, "label": "ENTITY"})
        return entities
