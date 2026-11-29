"""Task 7: Integrated NLP Pipeline."""
from typing import Any
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from src.task1_text_cleaning import clean_and_tokenize
from src.task2_stemm_lemma import stem_and_lemmatize
from src.task5_word2vec import train_word2vec
from src.task6_Ngrams import generate_ngrams, count_ngrams


def analyze_documents(
    documents: list[str],
    use_lemmatization: bool = True,
    ngram_range: tuple[int, int] = (1, 2),
    vector_method: str = "tfidf"
) -> dict[str, Any]:
    """
    Perform comprehensive NLP analysis on a collection of documents.

    This pipeline integrates text preprocessing, vectorization, word embeddings,
    and n-gram analysis to provide a complete document analysis.

    Args:
        documents (list[str]): list of text documents to analyze.
        use_lemmatization (bool): If True, use lemmatization; else use stemming.
                                  Default is True.
        ngram_range (tuple[int, int]): Range of n-gram sizes for vectorization.
                                        Default is (1, 2).
        vector_method (str): Vectorization method - "bow" or "tfidf".
                            Default is "tfidf".

    Returns:
        dict[str, Any]: Comprehensive analysis results including preprocessed
                       documents, vectorization, embeddings, and n-gram analysis.

    Raises:
        TypeError: If documents is not a list or contains non-strings.
        ValueError: If documents is empty, has fewer than 2 documents,
                   vector_method is invalid, or ngram_range is invalid.

    Example:
        >>> docs = ["I love NLP", "NLP is fun", "Machine learning rocks"]
        >>> results = analyze_documents(docs)
        >>> results['preprocessed']['total_tokens']
        9
    """
    # Input validation
    if not isinstance(documents, list):
        raise TypeError("Documents must be a list")
    if any(not isinstance(text, str) for text in documents):
        raise TypeError("All documents must be strings")
    if not documents:
        raise ValueError("Documents cannot be empty")
    if len(documents) < 2:
        raise ValueError("At least 2 documents are required")
    if vector_method not in ("bow", "tfidf"):
        raise ValueError("vector_method must be 'bow' or 'tfidf'")
    if (
        not isinstance(ngram_range, tuple)
        or len(ngram_range) != 2
        or any(not isinstance(size, int) or isinstance(size, bool) for size in ngram_range)
        or ngram_range[0] < 1
        or ngram_range[0] > ngram_range[1]
    ):
        raise ValueError("Invalid ngram_range")

    # Step 1: Preprocess documents
    tokenized_docs = [clean_and_tokenize(doc) if doc.strip() else [] for doc in documents]
    preprocessed_docs = []
    for tokens in tokenized_docs:
        if not tokens:
            preprocessed_docs.append([])
            continue
        processed = stem_and_lemmatize(tokens)
        key = "lemmatized" if use_lemmatization else "stemmed"
        preprocessed_docs.append(processed[key])
    
    # Calculate preprocessing statistics
    total_tokens = sum(len(doc) for doc in preprocessed_docs)
    unique_tokens = len({token for doc in preprocessed_docs for token in doc})
    avg_doc_length = total_tokens / len(preprocessed_docs)
    
    # Step 2: Vectorization
    # Reconstruct text from processed tokens for vectorization
    vectorizer_class = CountVectorizer if vector_method == "bow" else TfidfVectorizer
    vectorizer = vectorizer_class(
        ngram_range=ngram_range,
        token_pattern=r"(?u)\b\w+\b"
    )
    vectorizer_texts = [" ".join(doc) for doc in preprocessed_docs]
    document_names = [f"doc_{index}" for index in range(len(documents))]
    if any(vectorizer_texts):
        matrix = vectorizer.fit_transform(vectorizer_texts)
        feature_names = vectorizer.get_feature_names_out()
        feature_df = pd.DataFrame(
            matrix.toarray(),
            index=document_names,
            columns=feature_names
        )
    else:
        feature_names = np.array([], dtype=str)
        feature_df = pd.DataFrame(index=document_names)
    
    # Step 3: Word embeddings
    # Filter out empty documents for Word2Vec
    non_empty_docs = [doc for doc in preprocessed_docs if doc]
    word2vec_model = train_word2vec(non_empty_docs) if non_empty_docs else None
    vocabulary_size = len(word2vec_model.wv) if word2vec_model is not None else 0
    vector_size = word2vec_model.vector_size if word2vec_model is not None else 100
    
    # Step 4: N-gram analysis
    # Combine all documents for n-gram analysis
    bigrams = [
        ngram
        for doc in preprocessed_docs
        if len(doc) >= 2
        for ngram in generate_ngrams(" ".join(doc), 2)
    ]
    trigrams = [
        ngram
        for doc in preprocessed_docs
        if len(doc) >= 3
        for ngram in generate_ngrams(" ".join(doc), 3)
    ]
    bigram_counts = count_ngrams(bigrams) if bigrams else {}
    trigram_counts = count_ngrams(trigrams) if trigrams else {}
    
    # Sort by frequency
    top_bigrams = sorted(
        bigram_counts.items(), key=lambda item: (-item[1], item[0])
    )[:10]
    top_trigrams = sorted(
        trigram_counts.items(), key=lambda item: (-item[1], item[0])
    )[:10]
    
    # Calculate bigram diversity
    bigram_diversity = (
        len(bigram_counts) / len(bigrams) if bigrams else 0.0
    )
    
    # Step 5: Document similarity
    if feature_df.shape[1]:
        similarity_values = cosine_similarity(feature_df)
    else:
        similarity_values = np.zeros((len(documents), len(documents)))
    similarity_df = pd.DataFrame(
        similarity_values,
        index=document_names,
        columns=document_names
    )
    
    # Compile results
    results = {
        "preprocessed": {
            "documents": preprocessed_docs,
            "total_tokens": total_tokens,
            "unique_tokens": unique_tokens,
            "avg_doc_length": round(avg_doc_length, 2)
        },
        "vectorization": {
            "method": vector_method,
            "feature_matrix": feature_df,
            "feature_names": list(feature_names),
            "shape": feature_df.shape
        },
        "word_embeddings": {
            "model": word2vec_model,
            "vocabulary_size": vocabulary_size,
            "vector_size": vector_size
        },
        "ngram_analysis": {
            "top_bigrams": top_bigrams,
            "top_trigrams": top_trigrams,
            "bigram_diversity": round(bigram_diversity, 3)
        },
        "document_similarity": similarity_df
    }
    
    return results


def find_similar_documents(
    doc_index: int,
    similarity_matrix: pd.DataFrame,
    top_n: int = 3
) -> list[tuple[int, float]]:
    """
    Find the most similar documents to a given document.

    Args:
        doc_index (int): Index of the document to find similarities for.
        similarity_matrix (pd.DataFrame): Document similarity matrix.
        top_n (int): Number of similar documents to return. Default is 3.

    Returns:
        list[tuple[int, float]]: list of (document_index, similarity_score) tuples,
                                 sorted by similarity in descending order.

    Raises:
        ValueError: If doc_index is out of range or top_n is invalid.
        TypeError: If similarity_matrix is not a DataFrame.

    Example:
        >>> sim_matrix = pd.DataFrame([[1.0, 0.8], [0.8, 1.0]])
        >>> find_similar_documents(0, sim_matrix, top_n=1)
        [(1, 0.8)]
    """
    if not isinstance(similarity_matrix, pd.DataFrame):
        raise TypeError("similarity_matrix must be a pandas DataFrame")
    if (
        not isinstance(doc_index, int)
        or isinstance(doc_index, bool)
        or doc_index < 0
        or doc_index >= len(similarity_matrix)
    ):
        raise ValueError("doc_index must be between 0 and the number of documents")
    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
        raise ValueError("top_n must be a positive integer")
    
    # Get similarity scores for the document (excluding itself)
    scores = similarity_matrix.iloc[doc_index].tolist()
    other_scores = [
        (index, float(score))
        for index, score in enumerate(scores)
        if index != doc_index
    ]

    # Sort by similarity score (descending)
    sorted_similarities = sorted(
        other_scores,
        key=lambda item: (-item[1], item[0])
    )
    
    # Extract document indices and scores
    result = []
    for doc_idx, score in sorted_similarities[:top_n]:
        result.append((doc_idx, round(score, 4)))
    
    return result


def get_document_keywords(
    doc_index: int,
    feature_matrix: pd.DataFrame,
    top_n: int = 5
) -> list[tuple[str, float]]:
    """
    Extract top keywords from a document based on feature scores.

    Args:
        doc_index (int): Index of the document to extract keywords from.
        feature_matrix (pd.DataFrame): Feature matrix (BoW or TF-IDF).
        top_n (int): Number of top keywords to return. Default is 5.

    Returns:
        list[tuple[str, float]]: list of (keyword, score) tuples,
                                 sorted by score in descending order.

    Raises:
        ValueError: If doc_index is out of range or top_n is invalid.
        TypeError: If feature_matrix is not a DataFrame.

    Example:
        >>> features = pd.DataFrame({'nlp': [0.9, 0.2], 'fun': [0.5, 0.8]})
        >>> get_document_keywords(0, features, top_n=2)
        [('nlp', 0.9), ('fun', 0.5)]
    """
    if not isinstance(feature_matrix, pd.DataFrame):
        raise TypeError("feature_matrix must be a pandas DataFrame")
    if (
        not isinstance(doc_index, int)
        or isinstance(doc_index, bool)
        or doc_index < 0
        or doc_index >= len(feature_matrix)
    ):
        raise ValueError("doc_index must be between 0 and the number of documents")
    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
        raise ValueError("top_n must be a positive integer")
    
    # Get feature scores for the document
    feature_scores = feature_matrix.iloc[doc_index]
    
    # Sort by score (descending) and get top N
    top_features = feature_scores.sort_values(ascending=False, kind="stable").head(top_n)
    
    # Convert to list of tuples
    result = [
        (str(feature), round(float(score), 4))
        for feature, score in top_features.items()
    ]
    
    return result


def compare_vectorization_methods(
    documents: list[str]
) -> dict[str, pd.DataFrame]:
    """
    Compare BoW and TF-IDF representations side-by-side.

    Args:
        documents (list[str]): list of text documents to compare.

    Returns:
        dict[str, pd.DataFrame]: dictionary with 'bow' and 'tfidf' DataFrames.

    Raises:
        TypeError: If documents is not a list or contains non-strings.
        ValueError: If documents is empty or has fewer than 2 documents.

    Example:
        >>> docs = ["I love NLP", "NLP is fun"]
        >>> comparison = compare_vectorization_methods(docs)
        >>> 'bow' in comparison and 'tfidf' in comparison
        True
    """
    if not isinstance(documents, list):
        raise TypeError("Documents must be a list")
    if any(not isinstance(text, str) for text in documents):
        raise TypeError("All documents must be strings")
    if not documents:
        raise ValueError("Documents cannot be empty")
    if len(documents) < 2:
        raise ValueError("At least 2 documents are required")
    
    # Run analysis with both methods
    bow_results = analyze_documents(documents, vector_method="bow")
    tfidf_results = analyze_documents(documents, vector_method="tfidf")
    
    return {
        "bow": bow_results['vectorization']['feature_matrix'],
        "tfidf": tfidf_results['vectorization']['feature_matrix']
    }


if __name__ == "__main__":
    # Example usage
    sample_documents = [
        "Natural language processing is amazing and fun to learn.",
        "Machine learning and NLP are related fields in AI.",
        "Deep learning models are powerful for NLP tasks.",
        "Python is great for machine learning and data science."
    ]
    
    print("=" * 80)
    print("INTEGRATED NLP PIPELINE ANALYSIS")
    print("=" * 80)
    
    # Run comprehensive analysis
    results = analyze_documents(
        sample_documents,
        use_lemmatization=True,
        ngram_range=(1, 2),
        vector_method="tfidf"
    )
    
    # Display results
    print("\n1. PREPROCESSING STATISTICS")
    print("-" * 80)
    print(f"Total tokens: {results['preprocessed']['total_tokens']}")
    print(f"Unique tokens: {results['preprocessed']['unique_tokens']}")
    print(f"Average document length: {results['preprocessed']['avg_doc_length']}")
    
    print("\n2. VECTORIZATION")
    print("-" * 80)
    print(f"Method: {results['vectorization']['method'].upper()}")
    print(f"Feature matrix shape: {results['vectorization']['shape']}")
    print(f"Number of features: {len(results['vectorization']['feature_names'])}")
    
    print("\n3. WORD EMBEDDINGS")
    print("-" * 80)
    print(f"Vocabulary size: {results['word_embeddings']['vocabulary_size']}")
    print(f"Vector dimensionality: {results['word_embeddings']['vector_size']}")
    
    print("\n4. N-GRAM ANALYSIS")
    print("-" * 80)
    print(f"Top 5 bigrams:")
    for bigram, count in results['ngram_analysis']['top_bigrams'][:5]:
        print(f"  {bigram}: {count}")
    print(f"Bigram diversity: {results['ngram_analysis']['bigram_diversity']}")
    
    print("\n5. DOCUMENT SIMILARITY")
    print("-" * 80)
    print("Similarity matrix:")
    print(results['document_similarity'])
    
    print("\n6. SIMILAR DOCUMENTS TO DOC_0")
    print("-" * 80)
    similar_docs = find_similar_documents(0, results['document_similarity'], top_n=2)
    for doc_idx, similarity in similar_docs:
        print(f"  Document {doc_idx}: {similarity:.4f}")
    
    print("\n7. TOP KEYWORDS IN DOC_0")
    print("-" * 80)
    keywords = get_document_keywords(0, results['vectorization']['feature_matrix'], top_n=5)
    for keyword, score in keywords:
        print(f"  {keyword}: {score:.4f}")
    
    print("\n8. COMPARISON: BOW vs TF-IDF")
    print("-" * 80)
    comparison = compare_vectorization_methods(sample_documents[:3])
    print("BoW shape:", comparison['bow'].shape)
    print("TF-IDF shape:", comparison['tfidf'].shape)
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
