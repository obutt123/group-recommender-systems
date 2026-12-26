"""Part 4 — Fair counterfactual explanations for group recommendations."""

from itertools import combinations

import numpy as np
import pandas as pd

DATA_DIR = "data"
RATINGS = f"{DATA_DIR}/ratings.csv"
MOVIES = f"{DATA_DIR}/movies.csv"


class SimpleGroupRecommender:
    def __init__(self, df):
        self.df = df
        self.user_item_matrix = df.pivot_table(
            index="userId", columns="movieId", values="rating", fill_value=0
        )
        self.item_popularity = df.groupby("movieId")["rating"].mean().to_dict()
        self.all_items = list(self.user_item_matrix.columns)
        print(f"Initialized with {len(self.all_items)} movies, {len(self.user_item_matrix)} users")

    def predict_individual_rating(self, user_id, item_id):
        try:
            if user_id in self.user_item_matrix.index and item_id in self.user_item_matrix.columns:
                r = self.user_item_matrix.loc[user_id, item_id]
                if r > 0:
                    return float(r)
            return float(self.item_popularity.get(item_id, 2.5))
        except Exception:
            return float(self.item_popularity.get(item_id, 2.5))

    def recommend_for_group(self, user_interactions, top_n=10):
        group_users = list(user_interactions.keys())
        item_scores = {}
        for item in self.all_items:
            ratings = [self.predict_individual_rating(u, item) for u in group_users]
            if ratings:
                item_scores[item] = float(np.mean(ratings))

        group_seen = set()
        for items in user_interactions.values():
            group_seen.update(items)

        candidates = {i: s for i, s in item_scores.items() if i not in group_seen}
        return sorted(candidates.keys(), key=lambda x: candidates[x], reverse=True)[:top_n]


class FairCounterfactualExplainer:
    def __init__(self, recommender, full_df, max_counterfactual_size=2):
        self.recommender = recommender
        self.full_df = full_df
        self.max_counterfactual_size = max_counterfactual_size

    def calculate_fairness_score(self, counterfactual_set, user_interactions):
        contributions = [
            len(set(items) & set(counterfactual_set)) for items in user_interactions.values()
        ]
        min_c = min(contributions) if contributions else 0
        involved = sum(1 for c in contributions if c > 0)
        std_c = float(np.std(contributions)) if len(contributions) > 1 else 0.0
        return (min_c * 2) + involved - (std_c * 0.5)

    def generate_explanation(self, group_users, target_item, top_n=10):
        original_interactions = {}
        for u in group_users:
            original_interactions[u] = self.full_df[self.full_df["userId"] == u]["movieId"].tolist()

        original_recs = self.recommender.recommend_for_group(original_interactions, top_n)
        print(f"\nOriginal Top-{top_n}: {original_recs}")

        if target_item not in original_recs:
            return f"Target item {target_item} is not in original top-{top_n}."

        all_group_items = set()
        for items in original_interactions.values():
            all_group_items.update(items)

        best_cf = None
        best_score = -float("inf")
        tested = 0

        for size in range(1, self.max_counterfactual_size + 1):
            for combo in combinations(all_group_items, size):
                tested += 1
                remove_set = set(combo)
                modified = {
                    u: [i for i in items if i not in remove_set]
                    for u, items in original_interactions.items()
                }
                new_recs = self.recommender.recommend_for_group(modified, top_n)
                if target_item not in new_recs:
                    score = self.calculate_fairness_score(remove_set, original_interactions)
                    if score > best_score:
                        best_score = score
                        best_cf = remove_set

        print(f"Tested {tested} counterfactual candidates.")
        if best_cf is None:
            return f"No counterfactual explanation found (max size {self.max_counterfactual_size})."
        return self._format_explanation(best_cf, original_interactions, target_item)

    def _format_explanation(self, cf_set, user_interactions, target_item):
        involvement = {}
        for item in cf_set:
            for u, items in user_interactions.items():
                if item in items:
                    involvement.setdefault(u, []).append(item)

        lines = [
            "=" * 60,
            "FAIR COUNTERFACTUAL EXPLANATION",
            "=" * 60,
            f"Target item: {target_item}",
            f"Counterfactual items removed: {cf_set}",
            "",
            f"Explanation: If your group had not interacted with {cf_set}, "
            f"then {target_item} would not be recommended.",
            "",
            "User involvement:",
        ]
        for u, items in involvement.items():
            lines.append(f"  - User {u}: {len(items)} item(s) contributed")
        lines.append(
            f"Involves {len(involvement)} of {len(user_interactions)} group members (fairer)."
        )
        return "\n".join(lines)


if __name__ == "__main__":
    ratings = pd.read_csv(RATINGS)
    _movies = pd.read_csv(MOVIES)

    rec = SimpleGroupRecommender(ratings)
    explainer = FairCounterfactualExplainer(rec, ratings, max_counterfactual_size=2)

    available_users = list(ratings["userId"].unique())
    group = available_users[:3]
    group_interactions = {
        u: ratings[ratings["userId"] == u]["movieId"].tolist() for u in group
    }
    top_recs = rec.recommend_for_group(group_interactions, top_n=5)
    print(f"\nGroup: {group}")
    print(f"Top-5 recommendations: {top_recs}")

    if top_recs:
        target = top_recs[0]
        print(explainer.generate_explanation(group, target, top_n=5))