import numpy as np


def logsumexp(a: np.ndarray) -> float:
    m = np.max(a)
    return float(m + np.log(np.sum(np.exp(a - m))))


def log_weights(reduced_energy: np.ndarray, log_q: np.ndarray) -> np.ndarray:
    # w(x) proportional to exp(-u(x)) / q(x); u is the reduced potential U / (kB T)
    return -reduced_energy - log_q


def normalized_weights(log_w: np.ndarray) -> np.ndarray:
    return np.exp(log_w - logsumexp(log_w))


def effective_sample_size(log_w: np.ndarray) -> float:
    # Kish: (sum w)^2 / sum w^2, evaluated in log space
    return float(np.exp(2 * logsumexp(log_w) - logsumexp(2 * log_w)))


def weighted_mean(observable: np.ndarray, log_w: np.ndarray) -> float:
    return float(np.sum(normalized_weights(log_w) * observable))
