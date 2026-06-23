import numpy as np


def personalized_pagerank(
    transition_matrix,
    start_index,
    alpha=0.85,
    max_iter=200,
    tolerance=1e-10
):
    """Compute Personalized PageRank scores.

    The random walk follows graph edges with probability alpha.
    With probability 1 - alpha, it returns to the target user.
    """
    n = transition_matrix.shape[0]

    P = transition_matrix.copy()

    personalization = np.zeros(n)
    personalization[start_index] = 1.0

    # Handle dangling nodes by redirecting them to the personalization vector.
    for i in range(n):
        if P[i].sum() == 0:
            P[i] = personalization

    scores = np.ones(n) / n

    for _ in range(max_iter):
        new_scores = alpha * P.T.dot(scores) + (1 - alpha) * personalization

        if np.linalg.norm(new_scores - scores, 1) < tolerance:
            scores = new_scores
            break

        scores = new_scores

    return scores


def global_pagerank(transition_matrix, alpha=0.85, max_iter=200, tolerance=1e-10):
    """Compute standard PageRank with a uniform teleportation vector."""
    n = transition_matrix.shape[0]

    P = transition_matrix.copy()
    teleport = np.ones(n) / n

    for i in range(n):
        if P[i].sum() == 0:
            P[i] = teleport

    scores = np.ones(n) / n

    for _ in range(max_iter):
        new_scores = alpha * P.T.dot(scores) + (1 - alpha) * teleport

        if np.linalg.norm(new_scores - scores, 1) < tolerance:
            scores = new_scores
            break

        scores = new_scores

    return scores
