from pathlib import Path

from src.data_loader import generate_random_user_likes, read_user_likes, train_test_split_user_likes
from src.recommenders import recommend_ppr, recommend_popular_movies, recommend_user_based_cf
from src.evaluation import evaluate_recommender
from src.explanations import explain_recommendation


def main():
    data_path = Path("data/sample_user_likes.txt")

    if not data_path.exists():
        generate_random_user_likes(data_path)

    user_likes = read_user_likes(data_path)

    target_user = "u1"

    print("Target user:", target_user)
    print("Liked movies:", user_likes[target_user])
    print()

    print("Personalized PageRank recommendations")
    ppr_recommendations = recommend_ppr(
        user_likes=user_likes,
        target_user=target_user,
        alpha=0.85,
        top_k=5
    )

    for movie, score in ppr_recommendations:
        print(movie, round(score, 6))
        print("Reason:", explain_recommendation(user_likes, target_user, movie))
    print()

    print("Popularity baseline recommendations")
    for movie, score in recommend_popular_movies(user_likes, top_k=5):
        print(movie, score)
    print()

    print("User-based collaborative filtering recommendations")
    for movie, score in recommend_user_based_cf(user_likes, target_user, top_k=5):
        print(movie, round(score, 6))
    print()

    train_likes, test_likes = train_test_split_user_likes(user_likes)

    results = evaluate_recommender(
        user_likes_train=train_likes,
        user_likes_test=test_likes,
        recommender_function=lambda user: recommend_ppr(train_likes, user, alpha=0.85, top_k=10),
        k=10
    )

    print("Evaluation results")
    for metric, value in results.items():
        print(metric, round(value, 4))


if __name__ == "__main__":
    main()
