import random
from pathlib import Path


def generate_random_user_likes(
    file_path,
    number_of_users=30,
    number_of_movies=80,
    min_likes=0,
    max_likes=10,
    seed=42
):
    """Generate a random user-movie interaction file.

    Each row represents one user.
    Each item in a row represents a movie liked by that user.
    """
    random.seed(seed)

    movies = [f"f{i}" for i in range(1, number_of_movies + 1)]
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, "w", encoding="utf-8") as file:
        for _ in range(number_of_users):
            number_of_likes = random.randint(min_likes, max_likes)
            liked_movies = random.sample(movies, number_of_likes)
            file.write(",".join(liked_movies) + "\n")


def read_user_likes(file_path):
    """Read user likes from a text file.

    The first row is mapped to u1, the second row to u2, and so on.
    Empty rows are allowed and represent cold-start users.
    """
    user_likes = {}
    file_path = Path(file_path)

    with open(file_path, "r", encoding="utf-8") as file:
        for row_index, line in enumerate(file):
            user_id = f"u{row_index + 1}"
            line = line.strip()

            if line == "":
                user_likes[user_id] = []
            else:
                movies = [movie.strip() for movie in line.split(",") if movie.strip()]
                user_likes[user_id] = movies

    return user_likes


def train_test_split_user_likes(user_likes, test_ratio=0.3, seed=42):
    """Split each user's liked movies into train and test sets.

    This is useful for evaluating a recommender system.
    For each user, some liked movies are hidden as test items.
    """
    random.seed(seed)

    train_likes = {}
    test_likes = {}

    for user, movies in user_likes.items():
        movies = list(movies)

        if len(movies) < 2:
            train_likes[user] = movies
            test_likes[user] = []
            continue

        random.shuffle(movies)
        test_size = max(1, int(len(movies) * test_ratio))

        test_likes[user] = movies[:test_size]
        train_likes[user] = movies[test_size:]

    return train_likes, test_likes
