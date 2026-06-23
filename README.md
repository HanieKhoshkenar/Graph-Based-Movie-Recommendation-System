# Graph-Based Movie Recommender System using Personalized PageRank

This project implements a graph-based movie recommender system using **Personalized PageRank (PPR)** on a user-movie bipartite graph.

The project is designed as a portfolio-ready machine learning and recommender systems project. It includes:

- Synthetic user-movie interaction generation
- User-movie bipartite graph construction
- Weighted and unweighted Personalized PageRank
- Popularity-based baseline recommender
- Collaborative filtering baseline
- Cold-start user handling
- Evaluation with Precision@K, Recall@K, HitRate@K, and NDCG@K
- Alpha sensitivity analysis
- Simple explainable recommendations
- Optional Multi-Armed Bandit extension for adaptive recommendation
- Streamlit demo app

## Project Idea

A user and a movie are connected if the user liked or positively rated that movie.  
Personalized PageRank starts from a target user and ranks nearby movies in the graph.

This makes the recommendation personalized because the random walk repeatedly restarts from the target user.

## PageRank vs Personalized PageRank

**Standard PageRank** gives one global importance score for each node.

**Personalized PageRank** gives scores relative to a specific user or starting node.

In movie recommendation:

- Standard PageRank recommends globally important or popular movies.
- Personalized PageRank recommends movies close to a specific user's taste.

## Project Structure

```text
movie_ppr_recommender_project/
│
├── README.md
├── requirements.txt
├── app.py
├── run_demo.py
│
├── data/
│   └── sample_user_likes.txt
│
├── notebooks/
│   └── 01_personalized_pagerank_recommender.ipynb
│
├── results/
│
└── src/
    ├── __init__.py
    ├── data_loader.py
    ├── graph_builder.py
    ├── pagerank.py
    ├── recommenders.py
    ├── evaluation.py
    ├── bandit.py
    └── explanations.py
```

## Quick Start

Install requirements:

```bash
pip install -r requirements.txt
```

Run the demo:

```bash
python run_demo.py
```

Run the Streamlit app:

```bash
streamlit run app.py
```

## Input Format

The input file contains one user per row.  
Each row contains the liked movies of that user.

Example:

```text
f1,f100,f55
f2,f10
f3,f4,f5
```

The first row represents user `u1`, the second row represents user `u2`, and so on.

## Methods

### 1. Popularity Baseline

Recommends the most liked movies overall.

### 2. User-Based Collaborative Filtering

Finds users with similar liked movies and recommends movies from similar users.

### 3. Personalized PageRank

Builds a user-movie graph and runs Personalized PageRank from the target user.

### 4. Weighted Personalized PageRank

Uses edge weights based on ratings or interaction strength.

### 5. Cold Start Strategy

If a user has no liked movies, the system recommends popular movies.

### 6. Bandit Extension

A simple epsilon-greedy bandit can be used to adapt recommendations using user feedback.

## Evaluation Metrics

The project includes:

- Precision@K
- Recall@K
- HitRate@K
- NDCG@K
- Coverage

## Future Work

Possible improvements:

- Add MovieLens dataset support
- Add deep learning recommenders
- Add graph neural networks
- Add LLM-based recommendation explanations
- Add contextual bandits
- Add online learning with user feedback
