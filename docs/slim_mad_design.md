# SLiM-MAD — Sequential Least-Misery MMR with Adaptive Diversity

A diversification method for sequential group recommendation that balances relevance and intra-round diversity adaptively.

## Group Relevance Score
`groupScore(G, i) = α·min(pref(u, i)) + (1 - α)·max(pref(u, i))`
- α = 1 → Least Misery
- α = 0 → Most Pleasure
- default α = 0.7

## Adaptive Diversity Parameter
1. Compute group preference similarity: average pairwise cosine similarity of user rating vectors.
2. `λ_adaptive = λ · (1 - group_similarity)`
- Similar groups → lower λ (less diversity pressure, focus on relevance)
- Dissimilar groups → higher λ (more diversity to satisfy diverse tastes)

## Greedy Selection (MMR-style)
1. Pick first item with highest `groupScore`.
2. Iteratively pick the item maximizing:
   `(1 - λ_adaptive)·groupScore(G, i) + λ_adaptive·min_distance(i, L)`
   where `min_distance` = smallest Euclidean genre-vector distance to items already in `L`.

## Why It Works
- **Group-centric:** built on Least Misery / Most Pleasure from the start.
- **Context-aware diversity:** adaptive λ scales diversity to group similarity.
- **Efficient:** greedy with candidate set (≤ 100–200 items).
- **Proven foundation:** extends classic MMR for group settings.