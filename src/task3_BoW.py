"""Task 3: Bag of Words (BoW) Implementation."""
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import functools
import operator


def bag_of_words(texts: list[str]) -> pd.DataFrame:
    """
    Convert a list of text strings into a Bag of Words representation.

    Args:
        texts (list[str]): A list of text strings.

    Returns:
        pd.DataFrame: A DataFrame representing the Bag of Words model,
                      with words as columns and their frequencies as values.

    Raises:
        TypeError: If texts is not a list.
        ValueError: If texts is empty or contains non-string elements.

    Example:
        >>> texts = ["I love NLP", "NLP is fun"]
        >>> bag_of_words(texts)
           fun  i  is  love  nlp
        0    0  1   0     1    1
        1    1  0   1     0    1
    """
    if not isinstance(texts, list):
        raise TypeError("Input texts must be a list")
    if len(texts) == 0:
        raise ValueError("Input texts cannot be empty")
    if any(text for text in texts if not isinstance(text, str)):
        raise ValueError("All texts must be strings")
    
    texts = [text.lower() for text in texts]
    words = sorted(set(functools.reduce(operator.iadd, [text.split() for text in texts], [])))
    counts = {
        word: [text.count(word) for text in texts]
        for word in words
    }
    return pd.DataFrame(counts)


if __name__ == "__main__":
    texts = [
        "Converts a list of text strings into a Bag of Words representation",
        "The words that changed the strings",
        "Your duty words of the heart",
        "The Bag full of strings"
    ]
    print(bag_of_words(texts))
