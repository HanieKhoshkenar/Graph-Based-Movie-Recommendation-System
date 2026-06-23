from collections import Counter

import numpy as np

from .graph_builder import build_bipartite_graph, build_transition_matrix
from .pagerank import personalized_pagerank


def recommend_popular_movies(user_likes, top_k=10, excluded_movies=None):
    """Recommend the most frequently liked movies."""
    excluded_movies = set(excluded_movies or [])

    movie_counter = Counter()

    for movies in user_likes.values():
        movie_counter.update(movies)

    recommendations = [
        (movie, float(count))
        for movie, count in movie_counter.items()
        if movie not in excluded_movies
    ]

    recommendations.sort(key=lambda item: item[1], reverse=True)

    return recommendations[:top_k]


def jaccard_similarity(set_a, set_b):
    """Compute Jaccard similarity between two sets."""
    set_a = set(set_a)
    set_b = set(set_b)

    if len(set_a | set_b) == 0:
        return 0.0

    return len(set_a & set_b) / len(set_a | set_b)


def recommend_user_based_cf(user_likes, target_user, top_k=10, number_of_neighbors=5):
    """Recommend movies using user-based collaborative filtering."""
    target_likes = set(user_likes.get(target_user, []))

    if len(target_likes) == 0:
        return recommend_popular_movies(user_likes, top_k=top_k)

    similarities = []

    for user, movies in user_likes.items():
        if user == target_user:
            continue

        similarity = jaccard_similarity(target_likes, movies)
        similarities.append((user, similarity))

    similarities.sort(key=lambda item: item[1], reverse=True)
    nearest_users = similarities[:number_of_neighbors]

    movie_scores = Counter()

    for user, similarity in nearest_users:
        for movie in user_likes[user]:
            if movie not in target_likes:
                movie_scores[movie] += similarity

    recommendations = [(movie, score) for movie, score in movie_scores.items()]
    recommendations.sort(key=lambda item: item[1], reverse=True)

    return recommendations[:top_k]


def recommend_ppr(user_likes, target_user, alpha=0.85, top_k=10, ratings=None):
    """Recommend movies using Personalized PageRank.

    The target user is used as the personalization node.
    Movies already liked by the user are removed from the output.
    """
    liked_movies = set(user_likes.get(target_user, []))

    if len(liked_movies) == 0:
        return recommend_popular_movies(
            user_likes=user_likes,
            top_k=top_k,
            excluded_movies=liked_movies
        )

    graph = build_bipartite_graph(user_likes, ratings=ratings)
    transition_matrix, nodes, node_to_index = build_transition_matrix(graph)

    if target_user not in node_to_index:
        return recommend_popular_movies(user_likes, top_k=top_k)

    start_index = node_to_index[target_user]
    scores = personalized_pagerank(
        transition_matrix=transition_matrix,
        start_index=start_index,
        alpha=alpha
    )

    recommendations = []

    for node, score in zip(nodes, scores):
        if node.startswith("f") and node not in liked_movies:
            recommendations.append((node, float(score)))

    recommendations.sort(key=lambda item: item[1], reverse=True)

    return recommendations[:top_k]


def recommend_hybrid(user_likes, target_user, alpha=0.85, top_k=10, ppr_weight=0.7):
    """Combine Personalized PageRank and popularity scores."""
    ppr_recs = recommend_ppr(user_likes, target_user, alpha=alpha, top_k=100)
    pop_recs = recommend_popular_movies(user_likes, top_k=100)

    ppr_scores = dict(ppr_recs)
    pop_scores = dict(pop_recs)

    max_ppr = max(ppr_scores.values()) if ppr_scores else 1.0
    max_pop = max(pop_scores.values()) if pop_scores else 1.0

    all_movies = set(ppr_scores) | set(pop_scores)
    combined = []

    for movie in all_movies:
        normalized_ppr = ppr_scores.get(movie, 0.0) / max_ppr
        normalized_pop = pop_scores.get(movie, 0.0) / max_pop

        score = ppr_weight * normalized_ppr + (1 - ppr_weight) * normalized_pop
        combined.append((movie, score))

    combined.sort(key=lambda item: item[1], reverse=True)

    return combined[:top_k]
