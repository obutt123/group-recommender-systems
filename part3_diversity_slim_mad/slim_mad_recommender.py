import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

DATA_DIR = "data"
RATINGS = f"{DATA_DIR}/ratings.csv"
MOVIES = f"{DATA_DIR}/movies.csv"


class SLiM_MAD_Recommender:
    def __init__(self, lambda_param=0.6, alpha=0.7, candidate_size=50):
        self.lambda_param = lambda_param
        self.alpha = alpha
        self.candidate_size = candidate_size

    def _extract_genres(self, movies_df):
        all_genres = set()
        for g in movies_df["genres"]:
            if g != "(no genres listed)":
                all_genres.update(g.split("|"))
        self.genre_to_idx = {gen: i for i, gen in enumerate(sorted(all_genres))}
        self.num_genres = len(self.genre_to_idx)
        vectors = []
        for _, m in movies_df.iterrows():
            v = np.zeros(self.num_genres)
            if m["genres"] != "(no genres listed)":
                for gen in m["genres"].split("|"):
                    v[self.genre_to_idx[gen]] = 1
            vectors.append(v)
        return np.array(vectors)

    def _calculate_group_preference_similarity(self, group_ratings):
        user_vectors = []
        for uid in group_ratings["userId"].unique():
            ur = group_ratings[group_ratings["userId"] == uid]
            v = np.zeros(len(self.movie_id_to_idx))
            for _, r in ur.iterrows():
                if r["movieId"] in self.movie_id_to_idx:
                    v[self.movie_id_to_idx[r["movieId"]]] = r["rating"]
            user_vectors.append(v)
        if len(user_vectors) <= 1:
            return 0.5
        sim = cosine_similarity(user_vectors)
        np.fill_diagonal(sim, 0)
        n_pairs = len(user_vectors) * (len(user_vectors) - 1)
        return float(max(0.0, min(1.0, np.sum(sim) / n_pairs))) if n_pairs else 0.5

    def _group_score(self, movie_id, group_ratings):
        ratings = []
        for uid in group_ratings["userId"].unique():
            r = group_ratings[
                (group_ratings["userId"] == uid) & (group_ratings["movieId"] == movie_id)
            ]
            if not r.empty:
                ratings.append(r["rating"].iloc[0])
            else:
                avg = group_ratings[group_ratings["userId"] == uid]["rating"].mean()
                ratings.append(avg if not np.isnan(avg) else 2.5)
        if not ratings:
            return 0.0
        return self.alpha * min(ratings) + (1 - self.alpha) * max(ratings)

    def _get_candidate_set(self, group_ratings, movies_df, k):
        scores = [
            (mid, self._group_score(mid, group_ratings))
            for mid in movies_df["movieId"].unique()
        ]
        scores.sort(key=lambda x: x[1], reverse=True)
        return [mid for mid, _ in scores[:k]]

    def _distance(self, m1, m2):
        if m1 in self.movie_id_to_idx and m2 in self.movie_id_to_idx:
            i1, i2 = self.movie_id_to_idx[m1], self.movie_id_to_idx[m2]
            return float(np.linalg.norm(self.genre_vectors[i1] - self.genre_vectors[i2]))
        return 1.0

    def recommend(self, group_ratings, movies_df, k=10):
        self.movie_id_to_idx = {mid: i for i, mid in enumerate(movies_df["movieId"])}
        self.genre_vectors = self._extract_genres(movies_df)

        group_sim = self._calculate_group_preference_similarity(group_ratings)
        lam = self.lambda_param * (1 - group_sim)
        print(f"Group similarity: {group_sim:.3f} | Adaptive lambda: {lam:.3f}")

        candidates = self._get_candidate_set(group_ratings, movies_df, self.candidate_size)
        if not candidates:
            return []

        L = []
        first = max(candidates, key=lambda x: self._group_score(x, group_ratings))
        L.append(first)
        candidates.remove(first)

        max_dist = np.sqrt(self.num_genres) if self.num_genres > 0 else 1.0
        while len(L) < k and candidates:
            best, best_score = None, -1
            for mid in candidates:
                relevance = self._group_score(mid, group_ratings)
                min_d = min(self._distance(mid, sel) for sel in L)
                norm_d = min_d / max_dist if max_dist > 0 else 0.0
                score = (1 - lam) * relevance + lam * norm_d
                if score > best_score:
                    best_score, best = score, mid
            if best is None:
                break
            L.append(best)
            candidates.remove(best)
        return L

    def evaluate_diversity(self, recs):
        if len(recs) <= 1:
            return 0.0
        total = count = 0
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                total += self._distance(recs[i], recs[j])
                count += 1
        max_dist = np.sqrt(self.num_genres) if self.num_genres > 0 else 1.0
        return (total / count) / max_dist if count and max_dist else 0.0


class MMR_Baseline:
    def __init__(self, lambda_param=0.6, candidate_size=50):
        self.lambda_param = lambda_param
        self.candidate_size = candidate_size

    def _extract_genres(self, movies_df):
        all_genres = set()
        for g in movies_df["genres"]:
            if g != "(no genres listed)":
                all_genres.update(g.split("|"))
        self.genre_to_idx = {gen: i for i, gen in enumerate(sorted(all_genres))}
        self.num_genres = len(self.genre_to_idx)
        vecs = []
        for _, m in movies_df.iterrows():
            v = np.zeros(self.num_genres)
            if m["genres"] != "(no genres listed)":
                for gen in m["genres"].split("|"):
                    v[self.genre_to_idx[gen]] = 1
            vecs.append(v)
        return np.array(vecs)

    def _avg_group_score(self, movie_id, group_ratings):
        vals = []
        for uid in group_ratings["userId"].unique():
            r = group_ratings[
                (group_ratings["userId"] == uid) & (group_ratings["movieId"] == movie_id)
            ]
            if not r.empty:
                vals.append(r["rating"].iloc[0])
            else:
                avg = group_ratings[group_ratings["userId"] == uid]["rating"].mean()
                vals.append(avg if not np.isnan(avg) else 2.5)
        return float(np.mean(vals)) if vals else 0.0

    def _distance(self, m1, m2):
        if hasattr(self, "movie_id_to_idx") and m1 in self.movie_id_to_idx and m2 in self.movie_id_to_idx:
            i1, i2 = self.movie_id_to_idx[m1], self.movie_id_to_idx[m2]
            return float(np.linalg.norm(self.genre_vectors[i1] - self.genre_vectors[i2]))
        return 1.0

    def recommend(self, group_ratings, movies_df, k=10):
        self.movie_id_to_idx = {mid: i for i, mid in enumerate(movies_df["movieId"])}
        self.genre_vectors = self._extract_genres(movies_df)

        scores = [(mid, self._avg_group_score(mid, group_ratings)) for mid in movies_df["movieId"].unique()]
        scores.sort(key=lambda x: x[1], reverse=True)
        candidates = [mid for mid, _ in scores[: self.candidate_size]]
        if not candidates:
            return []

        L = [candidates.pop(0)]
        max_d = np.sqrt(self.num_genres) if self.num_genres > 0 else 1.0
        while len(L) < k and candidates:
            best, best_score = None, -1
            for mid in candidates:
                rel = self._avg_group_score(mid, group_ratings)
                max_sim = max(
                    1 - self._distance(mid, sel) / max_d for sel in L
                )
                score = (1 - self.lambda_param) * rel - self.lambda_param * max_sim
                if score > best_score:
                    best_score, best = score, mid
            if best is None:
                break
            L.append(best)
            candidates.remove(best)
        return L


def preprocess_data(movies_df, ratings_df):
    counts = ratings_df["movieId"].value_counts()
    popular = counts[counts >= 10].index
    return (
        movies_df[movies_df["movieId"].isin(popular)],
        ratings_df[ratings_df["movieId"].isin(popular)],
    )


def create_test_group(ratings_df, group_size=3):
    counts = ratings_df["userId"].value_counts()
    active = counts[counts >= 20].index
    selected = list(active[:group_size])
    return ratings_df[ratings_df["userId"].isin(selected)], selected


if __name__ == "__main__":
    movies = pd.read_csv(MOVIES)
    ratings = pd.read_csv(RATINGS)
    movies, ratings = preprocess_data(movies, ratings)

    group_ratings, users = create_test_group(ratings, group_size=3)
    print(f"Test group: {users} ({len(group_ratings)} ratings)")

    slim = SLiM_MAD_Recommender(lambda_param=0.6, alpha=0.7, candidate_size=50)
    mmr = MMR_Baseline(lambda_param=0.6, candidate_size=50)

    slim_recs = slim.recommend(group_ratings, movies, k=10)
    mmr_recs = mmr.recommend(group_ratings, movies, k=10)

    print("\nSLiM-MAD:")
    for i, mid in enumerate(slim_recs, 1):
        row = movies[movies["movieId"] == mid].iloc[0]
        print(f"  {i}. {row['title']} | {row['genres']}")

    print("\nMMR baseline:")
    for i, mid in enumerate(mmr_recs, 1):
        row = movies[movies["movieId"] == mid].iloc[0]
        print(f"  {i}. {row['title']} | {row['genres']}")

    print(f"\nDiversity — SLiM-MAD: {slim.evaluate_diversity(slim_recs):.3f}")
    print(f"Diversity — MMR     : {slim.evaluate_diversity(mmr_recs):.3f}")

    def genre_dist(recs):
        d = {}
        for mid in recs:
            g = movies[movies["movieId"] == mid]["genres"].iloc[0]
            if g != "(no genres listed)":
                for x in g.split("|"):
                    d[x] = d.get(x, 0) + 1
        return d

    print("\nSLiM-MAD genre coverage:", sorted(genre_dist(slim_recs).items(), key=lambda x: -x[1]))
    print("MMR genre coverage     :", sorted(genre_dist(mmr_recs).items(), key=lambda x: -x[1]))