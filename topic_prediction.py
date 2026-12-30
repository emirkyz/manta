from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

import manta
from manta._functions.english.english_preprocessor import clean_english_text
from manta._functions.english.english_text_encoder import counterize_english


def load_model_components(model_file="topic_model_components.npz"):
    """Load saved model components from npz file."""
    try:
        data = np.load(model_file, allow_pickle=True)
        W = data['W']
        H = data['H']
        vocab = data['vocab']

        # Load S matrix if present (NMTF models)
        S = data['S'] if 'S' in data else None

        # Handle different vocab formats - convert to list if needed
        if isinstance(vocab, np.ndarray):
            if vocab.ndim == 0:  # scalar array (single item)
                vocab = vocab.item()
            else:  # array of items
                vocab = vocab.tolist()

        print(f"Model components loaded from {model_file}")
        print(f"Vocabulary type: {type(vocab)}, length: {len(vocab) if hasattr(vocab, '__len__') else 'N/A'}")
        return W, H, vocab, S
    except FileNotFoundError:
        print(f"Model file {model_file} not found. Run training first.")
        return None, None, None, None
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None, None, None


def _normalize_scores(scores: np.ndarray, method: str) -> np.ndarray:
    """Normalize topic weights with the requested method."""
    if method == 'none':
        return scores
    if method == 'l1':
        total = scores.sum()
        return scores / total if total > 0 else scores
    if method == 'l2':
        norm = np.linalg.norm(scores)
        return scores / norm if norm > 0 else scores
    if method == 'minmax':
        span = scores.max() - scores.min()
        return (scores - scores.min()) / span if span > 0 else np.zeros_like(scores)
    if method == 'softmax':
        exp = np.exp(scores - scores.max())
        return exp / exp.sum()
    raise ValueError(f"Unknown normalization: {method}. Use 'l1', 'l2', 'minmax', 'softmax' or 'none'.")


def predict_topics(text, model_file="topic_model_components.npz", top_n=3, normalization='l1'):
    """
    Predict topics for new text using saved model components.

    Topic weights are the nonnegative least-squares fit of the document's
    TF vector onto the model's topic-word basis: H for NMF/PNMF and S @ H for
    NMTF, where row i of S @ H is the word distribution of document topic i.
    Words outside the model vocabulary are ignored; text with no known words
    returns None.

    Saved model files do not include the training IDF, so terms are weighted
    by log TF only.

    Args:
        text (str): Input text to analyze
        model_file (str): Path to saved model components
        top_n (int): Number of top topics to return
        normalization (str): 'l1', 'l2', 'minmax', 'softmax', or 'none'

    Returns:
        dict with 'raw_scores' (NNLS topic weights) and 'normalized_scores',
        each a list of (topic label, score) sorted by score, or None.
    """
    W, H, vocab, S = load_model_components(model_file)
    if H is None or vocab is None:
        return None

    sentence = clean_english_text([text], lemmatize=True)
    data = counterize_english(vocab, sentence, lemmatize=True)
    if not data or not data[0]:
        print("No known vocabulary words found in input text")
        return None

    # Log TF from real term counts
    counts = Counter(data[0])
    x = np.zeros(len(vocab))
    for idx, count in counts.items():
        x[idx] = 1 + np.log2(count)

    basis = S @ H if S is not None else H
    raw_scores, _ = nnls(basis.T, x)
    normalized = _normalize_scores(raw_scores, normalization)

    def ranked(scores):
        labeled = [(f"Topic {i + 1}", float(scores[i])) for i in range(len(scores))]
        return sorted(labeled, key=lambda item: item[1], reverse=True)[:top_n]

    return {
        'raw_scores': ranked(raw_scores),
        'normalized_scores': ranked(normalized),
    }


if __name__ == '__main__':
    # First, run the topic analysis and get W H (S) from the result object
    result = manta.run_topic_analysis()

    # After that, try predicting the topic for the new document
    if False:
        old_str = """
        Manchester City secured a crucial 2-1 victory over Arsenal at the Emirates Stadium, extending their lead at the top of the Premier League table to five points. Erling Haaland opened the scoring in the 23rd minute with a trademark finish, capitalizing on a perfectly weighted through ball from Kevin De Bruyne.
         claim their third consecutive Premier League title. Ayrıca bu kazanç, ingiltere liginde ilgiye sebep oldu
         """
        str ="""
        COVID-19 pandemic has underscored the need for a well-trained public health workforce to save lives through timely outbreaks detection and response  In Yemen  a country that is entering its seventh year of a protracted war  the ongoing conflict severely limited the country s capacity to implement effective preparedness and response measures to outbreaks including COVID-19  There are growing concerns that the virus may be circulating within communities undetected and unmitigated especially as underreporting continues in some areas of the country due to a lack of testing facilities  delays in seeking treatment  stigma  difficulty accessing treatment centers  the perceived risks of seeking care or for political issues  The Yemen Field Epidemiology Training Program  FETP  was launched in 2011 to address the shortage of a skilled public health workforce  with the objective of strengthening capacity in field epidemiology  Thus  events of public health importance can be detected and investigated in a timely and effective manner  During the COVID-19 pandemic  the Yemen FETP s response has been instrumental through participating in country-level coordination  planning  monitoring  and developing guidelines standard operating procedures and strengthening surveillance capacities  outbreak investigations  contact tracing  case management  infection prevention  and control  risk communication  and research  As the third wave is circulating with a steeper upward curve than the previous ones with possible new variants  the country will not be able to deal with a surge of cases as secondary care is extremely crippled  Since COVID-19 prevention and control are the only option available to reduce its grave impact on morbidity and mortality  health partners should support the Yemen FETP to strengthen the health system s response to future epidemics  One important lesson learned from the COVID-19 pandemic  especially in the Yemen context and applicable to developing and war-torn countries  is that access to outside experts becomes limited  therefore  it is crucial to invest in building national expertise to provide timely  cost-effective  and sustainable services that are culturally appropriate  It is also essential to build such expertise at the governorate and district levels  as they are normally the first respondents  and to provide them with the necessary tools for immediate response in order to overcome the disastrous delays
        """

        model_file = result.get("model_file", None)

        print("\n=== Testing save/load workflow ===")
        # Test the new prediction function with the same text
        test_predictions = predict_topics(str, model_file=model_file, top_n=5)
        if test_predictions:
            print("Top predictions using saved model:")
            for i in range(len(test_predictions['raw_scores'])):
                raw_topic, raw_score = test_predictions['raw_scores'][i]
                norm_topic, norm_score = test_predictions['normalized_scores'][i]
                print(f"{raw_topic} raw: {raw_score:.4f} | {norm_topic} normalized: {norm_score:.4f}")
