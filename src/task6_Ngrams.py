"""Task 6: N-gram Generation and Frequency Counting."""
from collections import Counter
from nltk import ngrams
from nltk.tokenize import word_tokenize
import nltk
import string


nltk.download('punkt', quiet=True)


def generate_ngrams(text: str, n: int) -> list[tuple[str, ...]]:
    """
    Generate N-grams from the input text.

    Args:
        text (str): The input text string.
        n (int): The size of the N-grams (e.g., n=2 for bigrams, n=3 for trigrams).

    Returns:
        list[tuple[str, ...]]: A list of N-grams as tuples.

    Raises:
        TypeError: If text is not a string or n is not an integer.
        ValueError: If text is empty or n is less than 1.

    Example:
        >>> generate_ngrams("I love NLP", 2)
        [('I', 'love'), ('love', 'NLP')]
    """
    if not isinstance(text, str):
        raise TypeError("Text must be a string")
    if not isinstance(n, int):
        raise TypeError("N must be an integer")

    text = text.strip()
    
    if text == '':
        raise ValueError("Text cannot be empty")
    if n < 1:
        raise ValueError("N must be at least 1")

    return list(ngrams(text.split(), n))


def count_ngrams(ngrams_list: list[tuple[str, ...]]) -> dict[tuple[str, ...], int]:
    """
    Count the frequency of each N-gram in the list.

    Args:
        ngrams_list (list[tuple[str, ...]]): A list of N-grams.

    Returns:
        dict[tuple[str, ...], int]: A dictionary where keys are N-grams and 
                                     values are their frequencies.

    Raises:
        TypeError: If ngrams_list is not a list.
        ValueError: If ngrams_list is empty.

    Example:
        >>> ngrams_list = [('I', 'love'), ('love', 'NLP'), ('I', 'love')]
        >>> count_ngrams(ngrams_list)
        {('I', 'love'): 2, ('love', 'NLP'): 1}
    """
    if not isinstance(ngrams_list, list):
        raise TypeError("N-grams list must be a list")
    if len(ngrams_list) == 0:
        raise ValueError("N-grams list cannot be empty")
    
    ngram_counts = Counter(ngrams_list)
    return dict(ngram_counts)


if __name__ == "__main__":

    text = "I love NLP and learning NLP techniques"

    # Generate bigrams
    bigrams = generate_ngrams(text, 2)
    print("Bigrams:", bigrams)

    # Count bigrams
    bigram_counts = count_ngrams(bigrams)
    print("\nBigram counts:", bigram_counts)
    
    # Generate trigrams
    trigrams = generate_ngrams(text, 3)
    print("\nTrigrams:", trigrams)
