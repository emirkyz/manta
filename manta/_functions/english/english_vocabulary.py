from typing import List, Optional, Set, Tuple
from collections import Counter

import nltk


def _extra_stopwords(languages) -> Set[str]:
    """Stopwords for languages beyond English, from NLTK's corpus.

    A multilingual corpus otherwise keeps its non-English function words: they
    are frequent, carry no topic, and correlate almost perfectly with each
    other, so NMF readily spends a whole topic on one language's articles and
    prepositions instead of on subject matter.
    """
    words: Set[str] = set()
    for language in languages or ():
        try:
            words.update(nltk.corpus.stopwords.words(language))
        except (OSError, LookupError) as exc:
            raise ValueError(
                f"No NLTK stopword list for language {language!r}. "
                "Run nltk.download('stopwords') or check the language name."
            ) from exc
    return words


def normalize_stopwords(words, lemmatize: bool) -> Set[str]:
    """Put caller-supplied stop words through the same transform as the corpus.

    Documents are stemmed (or lemmatized) after English stopword removal but
    before the vocabulary is built, so by this point a word written "findings"
    appears as "finding" (lemmatizer) or "find" (stemmer). A custom list must
    therefore be matched against transformed forms, not the forms as written.

    Both are kept, so a caller may pass either, and a list containing a word
    and its plural ("aim" and "aims") drops the single surviving form rather
    than half-matching. This is why removal happens here rather than in
    `preprocess`: filtering raw text alone would miss any word whose stopword
    form only emerges after lemmatization.
    """
    from .english_preprocessor import LEMMATIZER, STEMMER

    transform = LEMMATIZER.lemmatize if lemmatize else STEMMER.stem
    normalized: Set[str] = set()
    for word in words or ():
        word = str(word).strip().lower()
        if word:
            normalized.add(word)
            normalized.add(transform(word))
    return normalized


def create_english_vocab(cleaned_data: List[str], alanadi: str, lemmatize=False, emoji_map=None,
                         min_df: Optional[float] = None, max_df: Optional[float] = None,
                         extra_stopword_languages=None, custom_stopwords=None) -> Tuple[List[str], int]:
    """
    Creates a vocabulary list from preprocessed text data.

    This function takes preprocessed text data and creates a vocabulary by extracting unique tokens
    from all documents. The tokens are sorted alphabetically to create a consistent vocabulary order.

    Args:
        cleaned_data (List[str]): List of preprocessed text documents
        alanadi (str): Name of the field/column containing the text data (used for logging)
        lemmatize (bool, optional): Whether lemmatization was applied during preprocessing.
                                  Defaults to False.
        emoji_map (EmojiMap, optional): Emoji mapping instance used during preprocessing.
                                      Defaults to None.
        min_df: Drop terms appearing in fewer documents than this. An int is a document
            count, a float in (0, 1) a proportion of the corpus. None disables the floor.
        max_df: Drop terms appearing in more documents than this, same units as min_df.
            None disables the ceiling.
        extra_stopword_languages: Iterable of NLTK language names whose stopwords to drop
            in addition to English, e.g. ("german", "spanish"). For corpora that are mostly
            English but contain other languages.
        custom_stopwords: Iterable of corpus-specific terms to drop, beyond the generic
            English list. Academic abstracts, for instance, share a register ("aim",
            "method", "finding", "conclusion") that is frequent, uninformative, and
            otherwise forms its own topic. Matched against both the given form and its
            stemmed/lemmatized form, so either may be passed.

    Returns:
        tuple: A tuple containing:
            - list: Sorted vocabulary list of unique tokens
            - int: Number of documents processed

    Note:
        The input cleaned_data should already be preprocessed using functions like
        clean_english_text() which handle tokenization, lemmatization, and other
        text cleaning steps.

        Document-frequency pruning is off by default, so callers that pass neither
        threshold keep every token, as before. Pruning only decides which terms enter
        the vocabulary; use `apply_vocab_to_text` to drop the removed terms from the
        documents themselves, which the encoder requires.
    """
    if lemmatize:
            print("Lemmatization is enabled")
    else:
        print("Lemmatization is disabled")
    # Use Counter for efficient single-pass vocabulary building
    word_counter = Counter()
    document_frequency = Counter()
    for doc in cleaned_data:
        words = doc.split()
        word_counter.update(words)
        document_frequency.update(set(words))

    n_documents = len(cleaned_data)
    keep = set(word_counter)

    stopwords = _extra_stopwords(extra_stopword_languages)
    stopwords |= normalize_stopwords(custom_stopwords, lemmatize)
    if stopwords:
        keep -= stopwords

    def as_count(threshold, default):
        """Proportions come as floats in (0, 1); anything else is a document count."""
        if threshold is None:
            return default
        if isinstance(threshold, float) and 0 < threshold < 1:
            return threshold * n_documents
        return threshold

    floor = as_count(min_df, 0)
    ceiling = as_count(max_df, n_documents)
    if floor > 1 or ceiling < n_documents:
        keep = {word for word in keep if floor <= document_frequency[word] <= ceiling}

    # Extract unique words and sort them
    sozluk = sorted(keep)

    return sozluk, len(cleaned_data)


def apply_vocab_to_text(cleaned_data: List[str], vocab: List[str]) -> List[str]:
    """Drop tokens absent from `vocab` from every document.

    The encoder maps an unknown token to index 0, which is a real word rather
    than a reserved slot, so pruned tokens left in the text would all be counted
    as whichever term sorts first. Removing them here keeps the counts honest.
    """
    allowed = set(vocab)
    return [" ".join(word for word in doc.split() if word in allowed) for doc in cleaned_data]
