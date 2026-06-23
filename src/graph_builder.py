import numpy as np


def build_bipartite_graph(user_likes, ratings=None):
    """Build a weighted bipartite graph from user-movie interactions.

    Users and movies are both graph nodes.
    An edge connects a user to a movie if the user liked the movie.

    If ratings are provided, they are used as edge weights.
    Otherwise, every edge weight is 1.
    """
    graph = {}

    for user, movies in user_likes.items():
        graph.setdefault(user, {})

        for movie in movies:
            graph.setdefault(movie, {})

            if ratings is None:
                weight = 1.0
            else:
                weight = float(ratings.get((user, movie), 1.0))

            graph[user][movie] = weight
            graph[movie][user] = weight

    return graph


def build_transition_matrix(graph):
    """Convert a weighted graph into a row-stochastic transition matrix.

    P[i, j] is the probability of moving from node i to node j.
    Edge weights are normalized row-wise.
    """
    nodes = list(graph.keys())
    node_to_index = {node: index for index, node in enumerate(nodes)}

    n = len(nodes)
    transition_matrix = np.zeros((n, n))

    for node in nodes:
        i = node_to_index[node]
        neighbors = graph[node]

        total_weight = sum(neighbors.values())

        if total_weight == 0:
            continue

        for neighbor, weight in neighbors.items():
            j = node_to_index[neighbor]
            transition_matrix[i, j] = weight / total_weight

    return transition_matrix, nodes, node_to_index
