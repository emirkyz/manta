"""Pin word-level BPE merge order, frequencies and encoded documents."""

import pytest

from manta._functions.common_language.ngram_bpe import WordPairBPE


@pytest.mark.parametrize(
    "documents, vocab_size, limit, minimum, merges, encoded",
    [
        pytest.param(
            [[2, 3], [0, 1], [2, 3], [0, 1]], 4, 5, 2,
            [((2, 3), 4, 2)],
            [[4], [0, 1], [4], [0, 1]],
            id="first-seen-pair-wins-tie-at-vocab-limit",
        ),
        pytest.param(
            # Recounting the first document removes (0, 1) and reinserts it
            # behind (4, 5), even though both still have frequency two.
            [[0, 1, 0, 1, 2, 3, 2, 3, 2, 3], [4, 5, 4, 5]], 6, 8, 2,
            [((2, 3), 6, 3), ((4, 5), 7, 2)],
            [[0, 1, 0, 1, 6, 6, 6], [7, 7]],
            id="reinsertion-changes-tie-order",
        ),
        pytest.param(
            [[0, 0, 0, 0, 0]], 1, 4, 2,
            [((0, 0), 1, 4)],
            [[1, 1, 0]],
            id="count-overlaps-but-merge-disjoint-occurrences",
        ),
        pytest.param(
            # (1, 2) falls from three occurrences to one after (0, 1) wins.
            [[0, 1, 2], [0, 1, 2], [0, 1], [1, 2], [3, 4], [3, 4]], 5, 8, 2,
            [((0, 1), 5, 3), ((3, 4), 6, 2), ((5, 2), 7, 2)],
            [[7], [7], [5], [1, 2], [6], [6]],
            id="stale-frequency-and-newly-eligible-pair",
        ),
        pytest.param(
            [[], [0], [0, 1], [0, 1], [1]], 2, 5, 3,
            [],
            [[], [0], [0, 1], [0, 1], [1]],
            id="threshold-and-document-boundaries",
        ),
    ],
)
def test_merge_equivalence(documents, vocab_size, limit, minimum, merges, encoded):
    encoder = WordPairBPE(vocab_limit=limit, min_pair_frequency=minimum)
    result = encoder.fit_optimized(documents, vocab_size)

    assert encoder.merge_operations == merges
    assert [doc.tolist() for doc in result] == encoded
    assert encoder.current_vocab_size == vocab_size + len(merges)


def test_nested_phrase_reconstruction():
    vocabulary = ["heart", "failure", "patients"]
    encoder = WordPairBPE(vocab_limit=6)
    result = encoder.fit_optimized([[0, 1, 2], [0, 1, 2]], len(vocabulary), vocabulary)

    assert encoder.merge_operations == [((0, 1), 3, 2), ((3, 2), 4, 2)]
    assert [doc.tolist() for doc in result] == [[4], [4]]
    assert encoder.reconstruct_ngram_meaning(4, vocabulary) == "heart_failure_patients"


def test_ties_survive_the_250_merge_compaction_boundary():
    # Every pair occurs twice. Reverse token order to expose any ID-based tie break.
    pairs = [(token, token + 1) for token in range(502, -1, -2)]
    documents = [list(pair) for pair in pairs for _ in range(2)]
    vocab_size = 2 * len(pairs)
    encoder = WordPairBPE(vocab_limit=vocab_size + len(pairs))

    result = encoder.fit_optimized(documents, vocab_size)

    assert encoder.merge_operations == [
        (pair, vocab_size + index, 2) for index, pair in enumerate(pairs)
    ]
    assert [doc.tolist() for doc in result] == [
        [vocab_size + index // 2] for index in range(len(documents))
    ]
