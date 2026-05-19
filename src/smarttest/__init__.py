"""
SmartTest: Hybrid Test Case Prioritization with Feedback Loop

A 5-stream ensemble system combining:
- Stream 1: Historical ML Learning (LightGBM lambdarank + Random Forest)
- Stream 2: Semantic Analysis (sentence-transformer dense embeddings,
            with TF-IDF as a graceful fallback)
- Stream 3: Greedy Optimization (AGA-inspired)
- Stream 4: Reinforcement Learning (RETECS-inspired contextual bandit)
- Stream 5: History-rate Ranker (rolling failure-rate, baseline-aligned)

Plus: confidence-aware Reciprocal-Rank-Fusion ensemble + softmax adaptive
weighting + Page-Hinkley concept-drift detection + cold-start pre-warming.
Multi-seed evaluation with Wilcoxon signed-rank significance testing.
"""

__version__ = "2.3.0"
__author__ = "Kapil Rawat"
