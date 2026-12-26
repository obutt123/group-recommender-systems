# E-SDAA — Enhanced Satisfaction-Disagreement Aware Aggregation

Design of an improved sequential group recommendation method that adapts aggregation strategy to real-time group dynamics.

## Satisfaction Metric
`sat(u, Gr_j) = α·CoverageSat + β·PreferenceSat + γ·NoveltySat`
- **Coverage Sat** = |Gr_j ∩ TopK(u)| / k
- **Preference Sat** = avg(predicted rating) / 5.0
- **Novelty Sat** = 1 - |previously recommended ∩ Gr_j| / k

## Dynamic Weight Adjustment
`weight(u) = base + satisfaction_bonus + fairness_boost + diversity_factor`
- Users with lower prior satisfaction get more weight next round.

## Adaptive Aggregation (3 modes)
- **Collaborative** (low disagreement, high satisfaction): weighted avg
- **Consensus** (moderate): weighted avg × coverage penalty
- **Fairness** (high disagreement): `min(pred) + 0.5·avg(pred)`

## Memory & Forgetting
`current_weight = λ·immediate_sat + (1-λ)·historical_sat` with λ = 0.7.
Tracks per-user satisfaction trends and avoids repeating items across rounds.

## Why it helps sequential recommendations
- Dynamically switches strategy based on group state
- Balances short-term satisfaction with long-term fairness
- Reduces stagnation (anti-repetition), polarization (fairness mode), and cold-start effects (progressive learning)