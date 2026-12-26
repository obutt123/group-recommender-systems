from collections import defaultdict, deque
import random

import numpy as np
import pandas as pd

DATA_DIR = "data"
RATINGS = f"{DATA_DIR}/ratings.csv"
MOVIES = f"{DATA_DIR}/movies.csv"


class SequentialGroupRecommender:
    def __init__(self, ratings_df, movies_df, group_size=4):
        self.ratings = ratings_df
        self.movies = movies_df
        self.group_size = group_size
        self.user_item_matrix = None
        self.user_mean_ratings = None
        self.movie_popularity = None
        self.movie_id_to_title = dict(zip(movies_df["movieId"], movies_df["title"]))
        self.user_satisfaction_history = defaultdict(lambda: deque(maxlen=5))
        self.group_disagreement_history = defaultdict(lambda: deque(maxlen=5))

    def preprocess_data(self):
        self.user_item_matrix = self.ratings.pivot_table(
            index="userId", columns="movieId", values="rating"
        ).fillna(0)
        self.user_mean_ratings = self.ratings.groupby("userId")["rating"].mean()
        self.movie_popularity = self.ratings.groupby("movieId")["rating"].count()
        print(f"User-item matrix: {self.user_item_matrix.shape}")

    def get_individual_recommendations(self, user_id, n=50):
        if user_id not in self.user_item_matrix.index:
            return pd.Series()
        user_ratings = self.user_item_matrix.loc[user_id]
        unrated = user_ratings[user_ratings == 0].index
        popular = [mid for mid in unrated if self.movie_popularity.get(mid, 0) >= 10]
        if not popular:
            return pd.Series()

        user_mean = self.user_mean_ratings.get(user_id, 3.0)
        preds = {}
        for mid in popular:
            pop_score = np.log(self.movie_popularity.get(mid, 1))
            mr = self.ratings[self.ratings["movieId"] == mid]
            avg = mr["rating"].mean() if len(mr) else 3.5
            predicted = user_mean + (avg - 3.5) * 0.5
            preds[mid] = max(0.5, min(5.0, predicted + pop_score * 0.1))
        return pd.Series(preds).sort_values(ascending=False).head(n)

    def calculate_satisfaction(self, user_id, recommended_movies, k):
        if not recommended_movies:
            return 0.0
        user_preds = self.get_individual_recommendations(user_id, n=100)
        if user_preds.empty:
            rated = set(self.ratings[self.ratings["userId"] == user_id]["movieId"])
            return min(1.0, len(rated & set(recommended_movies)) / k)
        total = count = 0
        for mid in recommended_movies:
            if mid in user_preds:
                total += (user_preds[mid] - 0.5) / 4.5
                count += 1
        return 0.0 if count == 0 else min(1.0, max(0.0, total / count))

    def calculate_disagreement(self, satisfaction_scores):
        if not satisfaction_scores:
            return 0.0
        vals = list(satisfaction_scores.values())
        return max(vals) - min(vals)

    def adaptive_aggregation(self, group, individual_recs, iteration, prev_sat):
        if not individual_recs:
            return self.movie_popularity.sort_values(ascending=False).head(100)

        weights = {}
        for user in group:
            if iteration == 0:
                weights[user] = 1.0
            else:
                prev = prev_sat.get(user, 0.3)
                weights[user] = 1.0 + (0.5 - prev) * 2
        total_w = sum(weights.values()) or 1.0
        weights = {u: w / total_w for u, w in weights.items()}

        movie_scores = defaultdict(float)
        movie_sources = defaultdict(set)
        for user, recs in individual_recs.items():
            for mid, score in recs.items():
                movie_scores[mid] += score * weights[user]
                movie_sources[mid].add(user)

        final = {}
        for mid, score in movie_scores.items():
            coverage = len(movie_sources[mid]) / len(group)
            final[mid] = score * (1 + coverage * 0.2)
        return pd.Series(final).sort_values(ascending=False)

    def recommend_for_group(self, group, k, iteration, prev_sat=None):
        if prev_sat is None:
            prev_sat = {}
        individual_recs = {}
        valid_users = []
        for u in group:
            recs = self.get_individual_recommendations(u, n=50)
            if not recs.empty:
                individual_recs[u] = recs
                valid_users.append(u)

        if not individual_recs:
            recommended = self.movie_popularity.sort_values(ascending=False).head(k).index.tolist()
        else:
            group_scores = self.adaptive_aggregation(valid_users, individual_recs, iteration, prev_sat)
            recommended = group_scores.head(k).index.tolist()

        satisfaction = {u: self.calculate_satisfaction(u, recommended, k) for u in group}
        disagreement = self.calculate_disagreement(satisfaction)
        return recommended, satisfaction, disagreement

    def run_sequential_recommendations(self, group, k, num_iterations=3):
        all_recs, sat_hist, dis_hist = [], [], []
        prev_sat = {}
        seen = set()

        for it in range(num_iterations):
            recs, sat, dis = self.recommend_for_group(group, k, it, prev_sat)
            new_recs = [m for m in recs if m not in seen]
            if len(new_recs) < k:
                extra = [m for m in recs if m not in new_recs][: k - len(new_recs)]
                new_recs += extra
            recs = new_recs
            seen.update(recs)

            for u, s in sat.items():
                self.user_satisfaction_history[u].append(s)
            all_recs.append(recs)
            sat_hist.append(sat)
            dis_hist.append(dis)
            prev_sat = sat.copy()

            titles = [self.movie_id_to_title.get(m, f"ID:{m}") for m in recs]
            print(f"\n--- Iteration {it + 1} ---")
            print(f"Movies: {titles}")
            print(f"Satisfaction: {sat}")
            print(f"Disagreement: {dis:.3f}")

        return all_recs, sat_hist, dis_hist


def main():
    ratings = pd.read_csv(RATINGS)
    movies = pd.read_csv(MOVIES)
    rec = SequentialGroupRecommender(ratings, movies)
    rec.preprocess_data()

    print("\nRecommendation length: 1=short (1-2), 2=medium (3-6), 3=long (5-10)")
    try:
        choice = int(input("Enter choice (1-3): "))
    except (ValueError, EOFError):
        choice = 2
    k = {1: random.randint(1, 2), 2: random.randint(3, 6), 3: random.randint(5, 10)}.get(
        choice, random.randint(3, 6)
    )

    group = random.sample(list(rec.user_item_matrix.index), 4)
    print(f"\nSelected group: {group} | k = {k}")

    all_recs, sats, diss = rec.run_sequential_recommendations(group, k, num_iterations=3)
    avg_sat = np.mean([np.mean(list(s.values())) for s in sats])
    avg_dis = np.mean(diss)
    print(f"\nOverall: avg_satisfaction={avg_sat:.3f}, avg_disagreement={avg_dis:.3f}")


if __name__ == "__main__":
    main()