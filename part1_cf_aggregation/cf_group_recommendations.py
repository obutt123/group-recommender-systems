import numpy as np
import pandas as pd
from itertools import combinations

DATA_DIR = "data"
RATINGS = f"{DATA_DIR}/ratings.csv"
MOVIES = f"{DATA_DIR}/movies.csv"


def load_data():
    ratings = pd.read_csv(RATINGS)
    movies = pd.read_csv(MOVIES)
    print("Ratings preview:\n", ratings.head())
    print("\nMovies preview:\n", movies.head())
    print(f"\nTotal ratings: {len(ratings)}")
    return ratings, movies


# ---------- Similarities ----------

def pearson_correlation(user1_ratings, user2_ratings):
    common = user1_ratings.index.intersection(user2_ratings.index)
    if len(common) < 2:
        return 0.0
    r1 = user1_ratings[common]
    r2 = user2_ratings[common]
    m1, m2 = np.mean(r1), np.mean(r2)
    num = np.sum((r1 - m1) * (r2 - m2))
    den = np.sqrt(np.sum((r1 - m1) ** 2)) * np.sqrt(np.sum((r2 - m2) ** 2))
    return 0.0 if den == 0 else num / den


def adjusted_cosine_similarity(user1_ratings, user2_ratings, user_avg):
    common = user1_ratings.index.intersection(user2_ratings.index)
    if len(common) < 2:
        return 0.0
    r1, r2 = user1_ratings[common], user2_ratings[common]
    u1, u2 = user1_ratings.name, user2_ratings.name
    num = den1 = den2 = 0.0
    for movie in common:
        a1 = r1[movie] - user_avg[u1]
        a2 = r2[movie] - user_avg[u2]
        num += a1 * a2
        den1 += a1 ** 2
        den2 += a2 ** 2
    den = np.sqrt(den1) * np.sqrt(den2)
    return 0.0 if den == 0 else num / den


def jaccard_pearson_hybrid(user1_ratings, user2_ratings):
    common = user1_ratings.index.intersection(user2_ratings.index)
    union = user1_ratings.index.union(user2_ratings.index)
    if len(common) < 2:
        return 0.0
    jaccard = len(common) / len(union)
    pearson = pearson_correlation(user1_ratings, user2_ratings)
    return jaccard * pearson


# ---------- Rating prediction ----------

def _predict_with_similarity(user_id, movie_id, ratings_df, sim_fn, n_neighbors=50):
    user_ratings = ratings_df[ratings_df["userId"] == user_id]
    if user_ratings.empty:
        return 0.0
    other = ratings_df[(ratings_df["movieId"] == movie_id) & (ratings_df["userId"] != user_id)]
    if other.empty:
        return 0.0

    pivot = ratings_df.pivot(index="userId", columns="movieId", values="rating")
    if user_id not in pivot.index:
        return 0.0

    sims = []
    for _, row in other.iterrows():
        other_id = row["userId"]
        if other_id in pivot.index:
            sim = sim_fn(pivot.loc[user_id], pivot.loc[other_id])
            sims.append((other_id, sim, row["rating"]))

    sims.sort(key=lambda x: x[1], reverse=True)
    top = sims[:n_neighbors]
    num = sum(s * r for _, s, r in top)
    den = sum(abs(s) for _, s, _ in top)
    return 0.0 if den == 0 else num / den


def predict_rating_pearson(user_id, movie_id, ratings_df, n_neighbors=50):
    return _predict_with_similarity(
        user_id, movie_id, ratings_df, pearson_correlation, n_neighbors
    )


def predict_rating_adjusted_cosine(user_id, movie_id, ratings_df, n_neighbors=50):
    user_avg = ratings_df.groupby("userId")["rating"].mean()
    return _predict_with_similarity(
        user_id,
        movie_id,
        ratings_df,
        lambda a, b: adjusted_cosine_similarity(a, b, user_avg),
        n_neighbors,
    )


def predict_rating_hybrid(user_id, movie_id, ratings_df, n_neighbors=50):
    return _predict_with_similarity(
        user_id, movie_id, ratings_df, jaccard_pearson_hybrid, n_neighbors
    )


# ---------- Group aggregation ----------

def _individual_predictions(group_users, movie_id, ratings_df, predictor):
    preds = []
    for u in group_users:
        p = predictor(u, movie_id, ratings_df)
        if p > 0:
            preds.append(p)
    return preds


def group_recommendation_average(group_users, movies_df, ratings_df, top_n=5, predictor=predict_rating_pearson):
    scores = {}
    for mid in movies_df["movieId"].unique():
        preds = _individual_predictions(group_users, mid, ratings_df, predictor)
        if preds:
            scores[mid] = float(np.mean(preds))
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    out = []
    for mid, score in ranked:
        title = movies_df.loc[movies_df["movieId"] == mid, "title"].iloc[0]
        out.append((mid, title, score))
    return out


def group_recommendation_least_misery(group_users, movies_df, ratings_df, top_n=5, predictor=predict_rating_pearson):
    scores = {}
    for mid in movies_df["movieId"].unique():
        preds = _individual_predictions(group_users, mid, ratings_df, predictor)
        if preds:
            scores[mid] = float(np.min(preds))
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    out = []
    for mid, score in ranked:
        title = movies_df.loc[movies_df["movieId"] == mid, "title"].iloc[0]
        out.append((mid, title, score))
    return out


def group_disagreement(group_users, movie_id, ratings_df, predictor=predict_rating_pearson):
    preds = _individual_predictions(group_users, movie_id, ratings_df, predictor)
    return 0.0 if len(preds) < 2 else float(np.std(preds))


def group_recommendation_disagreement_aware(
    group_users, movies_df, ratings_df, top_n=5, predictor=predict_rating_pearson, alpha=0.3
):
    scores = {}
    for mid in movies_df["movieId"].unique():
        preds = _individual_predictions(group_users, mid, ratings_df, predictor)
        if preds:
            avg = float(np.mean(preds))
            dis = group_disagreement(group_users, mid, ratings_df, predictor)
            scores[mid] = avg - alpha * dis
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]
    out = []
    for mid, score in ranked:
        title = movies_df.loc[movies_df["movieId"] == mid, "title"].iloc[0]
        avg = float(np.mean(_individual_predictions(group_users, mid, ratings_df, predictor)))
        dis = group_disagreement(group_users, mid, ratings_df, predictor)
        out.append((mid, title, score, avg, dis))
    return out


# ---------- Demo ----------

if __name__ == "__main__":
    ratings, movies = load_data()

    print("\nSample point predictions (user 1, movie 1):")
    print("  Pearson        :", round(predict_rating_pearson(1, 1, ratings), 4))
    print("  Adjusted Cosine:", round(predict_rating_adjusted_cosine(1, 1, ratings), 4))
    print("  Hybrid         :", round(predict_rating_hybrid(1, 1, ratings), 4))

    group = [1, 2, 3]

    print("\nGroup recommendations — Average:")
    for i, (mid, title, score) in enumerate(
        group_recommendation_average(group, movies, ratings, top_n=5), 1
    ):
        print(f"  {i}. {title} | score={score:.4f}")

    print("\nGroup recommendations — Least Misery:")
    for i, (mid, title, score) in enumerate(
        group_recommendation_least_misery(group, movies, ratings, top_n=5), 1
    ):
        print(f"  {i}. {title} | score={score:.4f}")

    print("\nGroup recommendations — Disagreement-aware (alpha=0.3):")
    for i, (mid, title, score, avg, dis) in enumerate(
        group_recommendation_disagreement_aware(group, movies, ratings, top_n=5), 1
    ):
        print(f"  {i}. {title} | final={score:.4f}, avg={avg:.4f}, disagreement={dis:.4f}")