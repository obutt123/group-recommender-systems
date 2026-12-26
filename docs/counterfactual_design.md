# Fair Counterfactual Explanations for Group Recommendations

Goal: explain why an item was recommended to a group via **counterfactuals**, while keeping explanations **fair** across group members.

## Idea
Remove subsets of items from the group's interaction history, re-run the recommender, and find the minimal set that causes the target item to disappear from the recommendations.

## Fairness-aware selection
Among candidate counterfactual sets that remove the target item, choose the one that:
- Maximizes **minimum per-user contribution** (no user singled out)
- Maximizes **number of involved users** (group responsibility)
- Minimizes **std. deviation of contributions** (balanced)

Fairness score:
`fairness = 2·min_contribution + num_users_involved − 0.5·std(contributions)`

## Output
"If the group had not interacted with {A}, item {B} would not have been recommended."