import streamlit as st

from src.data_loader import read_user_likes
from src.recommenders import recommend_ppr, recommend_popular_movies, recommend_user_based_cf
from src.explanations import explain_recommendation


st.set_page_config(page_title="Movie PPR Recommender", layout="wide")

st.title("Graph-Based Movie Recommender System")
st.write("This demo uses Personalized PageRank on a user-movie bipartite graph.")

user_likes = read_user_likes("data/sample_user_likes.txt")
users = list(user_likes.keys())

target_user = st.selectbox("Select a user", users)
alpha = st.slider("Personalized PageRank alpha", min_value=0.50, max_value=0.95, value=0.85, step=0.05)
top_k = st.slider("Number of recommendations", min_value=1, max_value=10, value=5)

st.subheader("User profile")
st.write(user_likes[target_user])

method = st.selectbox(
    "Recommendation method",
    ["Personalized PageRank", "Popularity Baseline", "User-Based Collaborative Filtering"]
)

if method == "Personalized PageRank":
    recommendations = recommend_ppr(user_likes, target_user, alpha=alpha, top_k=top_k)
elif method == "Popularity Baseline":
    recommendations = recommend_popular_movies(user_likes, top_k=top_k)
else:
    recommendations = recommend_user_based_cf(user_likes, target_user, top_k=top_k)

st.subheader("Recommendations")

for movie, score in recommendations:
    st.write(f"**{movie}** — score: `{score:.6f}`")
    st.caption(explain_recommendation(user_likes, target_user, movie))
