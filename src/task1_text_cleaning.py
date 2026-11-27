"""Task 1: Text Cleaning and Tokenization."""
import re
import string
import nltk
from nltk.tokenize import word_tokenize


nltk.download('punkt')


def clean_and_tokenize(text: str) -> list[str]:
    """
    Clean text by removing punctuation, converting to lowercase, and tokenizing.

    Args:
        text (str): The input text string to clean and tokenize.

    Returns:
        List[str]: A list of tokens (words).

    Raises:
        ValueError: If text is None or empty.
        TypeError: If text is not a string.

    Example:
        >>> clean_and_tokenize("Hello, World!")
        ['hello', 'world']
    """
    if not isinstance(text, str):
        raise TypeError('Input text must be a string')
    if text is None or text.strip() == '':
        raise ValueError('Input text cannot be empty')
    
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    return word_tokenize(text)


if __name__ == "__main__":
    example_text = (
        "Cleans the input text by removing punctuation and converting it to lowercase, "
        "then tokenizes it into individual words."
    )
    print(clean_and_tokenize(example_text))

