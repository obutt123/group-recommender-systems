# Group Recommender Systems

End-to-end group recommendation pipeline on MovieLens `ml-latest-small`.

## Modules

- `part1_cf_aggregation/` — user-based CF (Pearson, adjusted cosine, hybrid) + group aggregation (average, least misery, disagreement-aware)
- `part2_sequential_esdaa/` — sequential group recommendation (Enhanced SDAA)
- `part3_diversity_slim_mad/` — SLiM-MAD diversification + MMR baseline
- `part4_counterfactual/` — fair counterfactual explanations
- `docs/` — design notes
- `presentations/` — project slides
- `data/` — MovieLens `ml-latest-small`

## Run

```bash
pip install -r requirements.txt
python part1_cf_aggregation/cf_group_recommendations.py
python part2_sequential_esdaa/sequential_group_recommender.py
python part3_diversity_slim_mad/slim_mad_recommender.py
python part4_counterfactual/fair_counterfactual_explainer.py