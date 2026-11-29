"""Task 4: TF-IDF Calculation."""
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
import functools
import operator


def calculate_tfidf(texts: list[str]) -> pd.DataFrame:
    """
    Convert a list of text strings into a TF-IDF representation.

    Args:
        texts (list[str]): A list of text strings.

    Returns:
        pd.DataFrame: A DataFrame representing the TF-IDF model,
                      with words as columns and their TF-IDF scores as values.

    Raises:
        TypeError: If texts is not a list.
        ValueError: If texts is empty or contains non-string elements.

    Example:
        >>> texts = ["I love NLP", "NLP is fun"]
        >>> calculate_tfidf(texts)
                fun         i        is      love       nlp
        0  0.000000  0.579739  0.000000  0.579739  0.447214
        1  0.652491  0.000000  0.652491  0.000000  0.385372
    """
    if not isinstance(texts, list):
        raise TypeError("Input texts must be a list")
    if len(texts) == 0:
        raise ValueError("Input texts cannot be empty")
    if any(text for text in texts if not isinstance(text, str)):
        raise ValueError("All texts must be strings")
    
    texts = [text.lower() for text in texts]
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(texts)
    return pd.DataFrame(X.toarray(), columns=vectorizer.get_feature_names_out())


if __name__ == "__main__":
    texts = [
        "Converts a list of text strings into a Bag of Words representation",
        "The words that changed the strings",
        "Your duty words of the heart",
        "The Bag full of strings"
    ]
    print(calculate_tfidf(texts))
    
