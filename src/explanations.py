def explain_recommendation(user_likes, target_user, movie):
    """Generate a simple rule-based explanation for a recommended movie."""
    target_likes = set(user_likes.get(target_user, []))

    similar_users = []

    for user, movies in user_likes.items():
        if user == target_user:
            continue

        movies = set(movies)

        if movie in movies and len(target_likes & movies) > 0:
            similar_users.append(user)

    if len(similar_users) == 0:
        return (
            f"{movie} is recommended because it is highly ranked by the graph-based "
            f"recommendation model."
        )

    users_text = ", ".join(similar_users[:3])

    return (
        f"{movie} is recommended because users such as {users_text} liked this movie "
        f"and also share movie preferences with {target_user}."
    )
