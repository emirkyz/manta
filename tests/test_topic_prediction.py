"""The standalone predictor must not invent evidence from unknown words.

The encoder mapped every out-of-vocabulary word to index 0, so a made-up word
counted as vocab[0] and was confidently assigned to a topic. The predictor also
binarised counts, scored NMTF against H instead of S @ H, and ignored its
normalization argument.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manta._functions.english.english_text_encoder import counterize_english  # noqa: E402
from topic_prediction import predict_topics  # noqa: E402

VOCAB = ["apple", "fruit", "orchard", "engine", "wheel", "road"]
H = np.array([[3, 2, 2, 0, 0, 0], [0, 0, 0, 3, 2, 2]], dtype=float)


def _model(tmp_path, **extra):
    f = tmp_path / "model.npz"
    np.savez(f, W=np.ones((4, 2)), H=H, vocab=np.array(VOCAB, dtype=object), **extra)
    return str(f)


def test_encoder_drops_unknown_words():
    assert counterize_english(VOCAB, ["apple zzqx road"], lemmatize=False) == [[0, 5]]


def test_unknown_words_give_no_prediction(tmp_path):
    assert predict_topics("zzqxzzqxzzqx", model_file=_model(tmp_path)) is None


def test_known_words_go_to_their_topic(tmp_path):
    out = predict_topics("engine wheel road", model_file=_model(tmp_path), top_n=2)
    assert out["normalized_scores"][0][0] == "Topic 2"
    assert out["normalized_scores"][1][1] == pytest.approx(0.0, abs=1e-9)


def test_nmtf_scores_use_s_times_h(tmp_path):
    # S swaps the clusters, so document topic 1 carries the vehicle words.
    s = np.array([[0.0, 1.0], [1.0, 0.0]])
    out = predict_topics("engine wheel road", model_file=_model(tmp_path, S=s), top_n=1)
    assert out["normalized_scores"][0][0] == "Topic 1"


def test_normalization_argument_is_honored(tmp_path):
    f = _model(tmp_path)
    l1 = dict(predict_topics("apple engine engine", model_file=f, normalization="l1")["normalized_scores"])
    l2 = dict(predict_topics("apple engine engine", model_file=f, normalization="l2")["normalized_scores"])
    assert sum(l1.values()) == pytest.approx(1.0)
    assert sum(v * v for v in l2.values()) == pytest.approx(1.0)


def test_repeated_words_count_more(tmp_path):
    f = _model(tmp_path)
    once = dict(predict_topics("apple engine", model_file=f, normalization="l1")["normalized_scores"])
    thrice = dict(predict_topics("apple engine engine engine", model_file=f, normalization="l1")["normalized_scores"])
    assert thrice["Topic 2"] > once["Topic 2"]
