from math import sqrt


def calculate_auto_ngram_count(vocab_size: int, k: float = 0.5) -> int:
    """
    Calculate the number of n-grams to discover based on vocabulary size.

    Formula: n_grams = int(sqrt(vocab_size) * k)

    Args:
        vocab_size: Current vocabulary size before BPE
        k: Scaling constant (default: 0.5)
           - k=0.5: Conservative (smaller vocab expansion)
           - k=1.0: Moderate (sqrt of vocab_size)
           - k=2.0: Aggressive (larger vocab expansion)

    Returns:
        int: Number of n-grams to discover

    Examples:
        vocab_size=10000, k=0.5 -> 50 n-grams
        vocab_size=10000, k=1.0 -> 100 n-grams
        vocab_size=50000, k=0.5 -> 112 n-grams
        vocab_size=50000, k=1.0 -> 224 n-grams
    """
    ngram_count = int(sqrt(vocab_size) * k)
    # Ensure at least some n-grams are discovered
    return max(ngram_count, 10)
