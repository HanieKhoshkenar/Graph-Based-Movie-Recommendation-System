import math


def precision_at_k(recommendations, relevant_items, k=10):
    """Compute Precision@K."""
    recommended_items = [item for item, _ in recommendations[:k]]
    relevant_items = set(relevant_items)

    if k == 0:
        return 0.0

    hits = len(set(recommended_items) & relevant_items)
    return hits / k


def recall_at_k(recommendations, relevant_items, k=10):
    """Compute Recall@K."""
    recommended_items = [item for item, _ in recommendations[:k]]
    relevant_items = set(relevant_items)

    if len(relevant_items) == 0:
        return 0.0

    hits = len(set(recommended_items) & relevant_items)
    return hits / len(relevant_items)


def hit_rate_at_k(recommendations, relevant_items, k=10):
    """Compute HitRate@K."""
    recommended_items = [item for item, _ in recommendations[:k]]
    relevant_items = set(relevant_items)

    return float(len(set(recommended_items) & relevant_items) > 0)


def ndcg_at_k(recommendations, relevant_items, k=10):
    """Compute NDCG@K."""
    recommended_items = [item for item, _ in recommendations[:k]]
    relevant_items = set(relevant_items)

    dcg = 0.0

    for index, item in enumerate(recommended_items):
        if item in relevant_items:
            dcg += 1 / math.log2(index + 2)

    ideal_hits = min(len(relevant_items), k)

    if ideal_hits == 0:
        return 0.0

    idcg = sum(1 / math.log2(index + 2) for index in range(ideal_hits))

    return dcg / idcg


def coverage(all_recommendations, all_movies):
    """Compute catalog coverage of recommendations."""
    recommended_movies = set()

    for recommendations in all_recommendations:
        for movie, _ in recommendations:
            recommended_movies.add(movie)

    if len(all_movies) == 0:
        return 0.0

    return len(recommended_movies) / len(all_movies)


def evaluate_recommender(user_likes_train, user_likes_test, recommender_function, k=10):
    """Evaluate a recommender function across users."""
    precision_values = []
    recall_values = []
    hit_rate_values = []
    ndcg_values = []
    all_recommendations = []

    all_movies = set()
    for movies in user_likes_train.values():
        all_movies.update(movies)

    for user, relevant_items in user_likes_test.items():
        if len(relevant_items) == 0:
            continue

        recommendations = recommender_function(user)
        all_recommendations.append(recommendations)

        precision_values.append(precision_at_k(recommendations, relevant_items, k=k))
        recall_values.append(recall_at_k(recommendations, relevant_items, k=k))
        hit_rate_values.append(hit_rate_at_k(recommendations, relevant_items, k=k))
        ndcg_values.append(ndcg_at_k(recommendations, relevant_items, k=k))

    if len(precision_values) == 0:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "hit_rate": 0.0,
            "ndcg": 0.0,
            "coverage": 0.0
        }

    return {
        "precision": sum(precision_values) / len(precision_values),
        "recall": sum(recall_values) / len(recall_values),
        "hit_rate": sum(hit_rate_values) / len(hit_rate_values),
        "ndcg": sum(ndcg_values) / len(ndcg_values),
        "coverage": coverage(all_recommendations, all_movies)
    }
