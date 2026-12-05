# Case data: rules-only vs. real Claude Haiku 5.5 agents (measured)

| | rules only (`final-v1-contact`, cloud) | Claude Haiku 5.5 (`20261205-152344-contact`, team laptop, Windows) |
|---|---|---|
| Strategist decision | – | dropped `wave_lock_date`, `wave_lock_status` (post_outcome); `packaging_revision_no`, `assortment_edition_no` as categorical codes |
| Reviewer | rule: accept | Claude: accept |
| DecisionTree, same folds | 0.861 | 0.866 |
| **Strict CV macro-F1** (split signature) | **0.911** | **0.908** |
| Duplicate-aware CV | 0.958 | 0.959 |
| Test-population estimate | 0.925 | 0.928 |
| LLM cost | $0 | 2 calls, 9,045 tokens, **$0.0020** |
| Wall clock | 486 s (4 threads, cloud) | 686 s (6 threads, laptop) |

All differences are within fold noise (fold std ≈ 0.035): on this clean dataset the agents neither help nor hurt.
Their value shows on data with semantic traps (`pitch/agent_value_demo.md`: hold-out 0.866 → 0.921).
Whether `wave_lock_*` is known at routing time is a business question for the case owner.

Claude reviewer (quote): *"OOF macro-F1 is 0.908, with fold scores ranging from 0.858 to 0.947. Rare classes are weak
(CONTACT_08 0.655 on 31 rows, CONTACT_12 0.759 on 29, CONTACT_10 0.818 on 40), but imbalance handling is already ..."*
