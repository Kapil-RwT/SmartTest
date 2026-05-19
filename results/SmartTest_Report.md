# SmartTest Experimental Report

*Generated automatically from `results/`. Hybrid 5-stream TCP — 1 seed(s), fusion = `rrf`, RL = True, LightGBM = True.*

## Aggregate performance

| dataset             |   SmartTest |   lightgbm_rank |   greedy |   sorted_failure_rate |   rf_only |   random |
|:--------------------|------------:|----------------:|---------:|----------------------:|----------:|---------:|
| rtci:codec          |      0.4167 |          0.4167 |   0.4167 |                0.4167 |    0.4167 |   0.4167 |
| rtci:compress       |      0.9062 |          0.9062 |   0.9052 |                0.9062 |    0.9062 |   0.4861 |
| rtci:imaging        |      0.5701 |          0.5563 |   0.5979 |                0.8618 |    0.5563 |   0.1313 |
| rtci:io             |      0.6569 |          0.7011 |   0.6351 |                0.5324 |    0.7011 |   0.5797 |
| rtci:lang           |      0.6768 |          0.4899 |   0.6768 |                0.601  |    0.4899 |   0.4899 |
| rtci:math           |      0.9641 |          0.965  |   0.9632 |                0.8524 |    0.965  |   0.4917 |
| retecs:paintcontrol |      0.7662 |          0.7403 |   0.7443 |                0.7613 |    0.7403 |   0.478  |
| retecs:iofrol       |      0.617  |          0.5954 |   0.6044 |                0.6161 |    0.5954 |   0.4901 |
| defects4j:Lang      |      0.911  |          0.8901 |   0.8928 |                0.8751 |    0.8901 |   0.4889 |
| defects4j:Math      |      0.9489 |          0.8869 |   0.9397 |                0.8969 |    0.8869 |   0.5036 |
| defects4j:Time      |      0.8779 |          0.8523 |   0.8107 |                0.7788 |    0.8523 |   0.5137 |
| defects4j:Cli       |      0.869  |          0.8536 |   0.8293 |                0.818  |    0.8536 |   0.4894 |
| defects4j:Csv       |      0.7911 |          0.7163 |   0.7701 |                0.7557 |    0.7163 |   0.4976 |

### Mean APFD across datasets (mean over seeds)

- **SmartTest**: 0.7671
- **greedy**: 0.7528
- **sorted_failure_rate**: 0.7440
- **lightgbm_rank**: 0.7362
- **rf_only**: 0.7362
- **random**: 0.4659

**Best method on average:** `SmartTest`

**Wins per method:** {'SmartTest': 10, 'greedy': 0, 'sorted_failure_rate': 1, 'lightgbm_rank': 2, 'rf_only': 0, 'random': 0}


## Figures

![Comparison](figures/comparison_bars.png)

![Learning curves](figures/learning_curves.png)

![Weight evolution](figures/weight_evolution.png)
