import pytest

from manta._functions.english.english_vocabulary import (
    apply_vocab_to_text,
    create_english_vocab,
    normalize_stopwords,
)


DOCS = [
    "nurse care missed shift",
    "nurse care rationing shift",
    "nurse staffing shift",
    "und von der pflege",
    "nurse ward shift",
]


def test_no_thresholds_keeps_every_term():
    """Default behaviour is unchanged: callers passing nothing keep the full vocabulary."""
    vocab, n = create_english_vocab(DOCS, "text")
    assert n == len(DOCS)
    assert set(vocab) == {w for doc in DOCS for w in doc.split()}


def test_min_df_drops_rare_terms():
    vocab, _ = create_english_vocab(DOCS, "text", min_df=2)
    assert "nurse" in vocab and "care" in vocab
    # Each appears in exactly one document.
    for rare in ("missed", "rationing", "staffing", "ward", "pflege"):
        assert rare not in vocab


def test_max_df_drops_ubiquitous_terms():
    # "shift" is in 4 of 5 documents, "nurse" in 4 of 5; both exceed 0.5.
    vocab, _ = create_english_vocab(DOCS, "text", max_df=0.5)
    assert "shift" not in vocab
    assert "nurse" not in vocab
    assert "missed" in vocab


def test_min_df_accepts_absolute_counts_and_proportions():
    by_count, _ = create_english_vocab(DOCS, "text", min_df=2)
    by_proportion, _ = create_english_vocab(DOCS, "text", min_df=0.4)  # 0.4 * 5 == 2
    assert by_count == by_proportion


def test_extra_stopword_languages_remove_foreign_function_words():
    """The failure this exists to prevent: a topic made of one language's articles."""
    vocab, _ = create_english_vocab(DOCS, "text", extra_stopword_languages=["german"])
    for stopword in ("und", "von", "der"):
        assert stopword not in vocab
    assert "pflege" in vocab  # a real German word, not a stopword, is kept
    assert "nurse" in vocab


def test_unknown_stopword_language_is_rejected():
    with pytest.raises(ValueError, match="No NLTK stopword list"):
        create_english_vocab(DOCS, "text", extra_stopword_languages=["klingon"])


def test_apply_vocab_to_text_removes_pruned_tokens():
    """The encoder maps unknown tokens to index 0, a real word, so they must leave the text."""
    vocab, _ = create_english_vocab(DOCS, "text", min_df=2)
    pruned = apply_vocab_to_text(DOCS, vocab)
    allowed = set(vocab)
    for doc in pruned:
        assert all(word in allowed for word in doc.split())
    # A document of entirely pruned terms becomes empty rather than being mismapped.
    assert pruned[3] == ""


def test_custom_stopwords_are_removed():
    vocab, _ = create_english_vocab(DOCS, "text", custom_stopwords=["nurse", "shift"])
    assert "nurse" not in vocab and "shift" not in vocab
    assert "care" in vocab


def test_custom_stopwords_match_the_transformed_form():
    """A caller may pass either surface or lemma; both must match.

    The corpus is lemmatized before the vocabulary is built, so "findings" in
    the documents is already "finding". Matching only the form as written would
    silently drop nothing.
    """
    docs = ["finding result nurse", "finding nurse care"]
    vocab, _ = create_english_vocab(docs, "text", lemmatize=True,
                                    custom_stopwords=["findings", "results"])
    assert "finding" not in vocab
    assert "result" not in vocab
    assert "nurse" in vocab


def test_normalize_stopwords_keeps_both_forms():
    lemmatized = normalize_stopwords(["findings"], lemmatize=True)
    assert {"findings", "finding"} <= lemmatized
    stemmed = normalize_stopwords(["findings"], lemmatize=False)
    assert {"findings", "find"} <= stemmed


def test_custom_stopwords_ignore_case_and_blanks():
    vocab, _ = create_english_vocab(DOCS, "text", custom_stopwords=["  NURSE ", "", None and ""])
    assert "nurse" not in vocab
