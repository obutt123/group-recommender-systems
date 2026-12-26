# Group Recommender Systems

End-to-end group recommendation pipeline on the MovieLens `ml-latest-small` dataset.

## Modules

- `part1_cf_aggregation/` — user-based collaborative filtering (Pearson, adjusted cosine, hybrid similarity) and group aggregation (average, least misery, disagreement-aware)
- `part2_sequential_esdaa/` — sequential group recommendation with adaptive weighting
- `part3_diversity_slim_mad/` — diversity-aware group recommendation (SLiM-MAD) and MMR baseline
- `part4_counterfactual/` — fair counterfactual explanations for group recommendations
- `docs/` — design notes and theoretical descriptions
- `data/` — MovieLens `ml-latest-small` CSV files

## Dataset

MovieLens `ml-latest-small` (links.csv, movies.csv, ratings.csv, tags.csv, README.txt). Small, included in `data/`.

## Run

```bash
pip install -r requirements.txt
python part1_cf_aggregation/cf_group_recommendations.py