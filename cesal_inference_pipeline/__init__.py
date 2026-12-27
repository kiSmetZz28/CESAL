"""Inference pipeline: collaborative edge (Q-BAT) + cloud (BAT) anomaly detection.

1. edge   -- the Q-BAT trio scores every test block; majority vote gives the edge verdicts
2. route  -- Mahalanobis routing selects a share of the blocks for the cloud
3. cloud  -- BAT re-scores the routed blocks
4. hybrid -- merge edge + cloud verdicts and report metrics

Run: python run.py infer os
  (or python -m cesal_inference_pipeline.run --config outputs/os/s59/config/inference.yaml)
all_trios evaluates Q-BAT and the hybrid over every trio of learners (python run.py trios os).
"""
