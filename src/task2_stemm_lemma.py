"""Task 2: Stemming and Lemmatization."""
import nltk
from nltk.stem import PorterStemmer, WordNetLemmatizer


nltk.download('punkt')
nltk.download('wordnet')


def stem_and_lemmatize(tokens: list[str]) -> dict[str, list[str]]:
    """
    Apply stemming and lemmatization to input tokens.

    Args:
        tokens (list[str]): A list of tokens (words).

    Returns:
        dict[str, list[str]]: A dictionary with 'original', 'stemmed', and 
                             'lemmatized' token lists.

    Raises:
        TypeError: If tokens is not a list.
        ValueError: If tokens is empty or contains non-string elements.

    Example:
        >>> stem_and_lemmatize(['running', 'cats'])
        {'original': ['running', 'cats'], 'stemmed': ['run', 'cat'], 
         'lemmatized': ['running', 'cat']}
    """
    if not isinstance(tokens, list):
        raise TypeError("Input tokens must be a list")
    if len(tokens) == 0:
        raise ValueError("Input tokens cannot be empty")
    if any(x for x in tokens if not isinstance(x, str)):
        raise ValueError("All tokens must be strings")

    stemmer = PorterStemmer()
    lemmatizer = WordNetLemmatizer()

    return {
        "original": tokens,
        "stemmed": [stemmer.stem(word) for word in tokens],
        "lemmatized": [lemmatizer.lemmatize(word) for word in tokens]
    }


if __name__ == "__main__":
    example_tokens = ['goes', 'worlds', 'done', 'being', 'undefined']
    result = stem_and_lemmatize(example_tokens)
    print(f"Original: {result['original']}")
    print(f"Stemmed: {result['stemmed']}")
    print(f"Lemmatized: {result['lemmatized']}")
