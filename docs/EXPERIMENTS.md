# ModelSentinel – Experiment Notes

## 1. Objective

Evaluate whether production monitoring signals can predict potential ML model degradation in a simulated environment.

## 2. Synthetic Dataset

- Total samples: 10,000
- Total columns: 15
- Target: `degradation_next_window`
- Positive class: 3,716
- Negative class: 6,284

### Scenario Distribution

| Scenario | Samples |
|---|---:|
| Healthy | 4,058 |
| Drift with degradation | 2,444 |
| Benign drift | 2,050 |
| Concept degradation | 1,448 |

## 3. Input Features

- `psi_mean`
- `psi_max`
- `ks_drift_ratio`
- `missing_rate`
- `unseen_category_ratio`
- `prediction_entropy`
- `confidence_mean`
- `latency_p95`
- `error_rate`
- `sample_count`

Scenario labels and future outcome fields were excluded from the predictive model inputs.

## 4. Model Configuration

### Random Forest
- Estimators: 200
- Maximum depth: 10
- Minimum samples per leaf: 5
- Class weighting: balanced

### PyTorch and TensorFlow
- Fully connected neural networks
- Hidden layer sizes: 64 and 32
- ReLU activation
- Dropout: 0.2 and 0.1
- Adam optimizer
- Learning rate: 0.001
- Training epochs: 30

## 5. Evaluation

| Model | Accuracy | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| Random Forest | 0.98 | 0.9901 | 0.9699 |
| PyTorch | 0.98 | 0.9879 | 0.9595 |
| TensorFlow | 0.98 | 0.9869 | 0.9598 |

## 6. Feature Importance

Random Forest feature importance:

| Feature | Importance |
|---|---:|
| error_rate | 0.3152 |
| prediction_entropy | 0.2945 |
| confidence_mean | 0.2923 |
| missing_rate | 0.0441 |
| unseen_category_ratio | 0.0330 |
| psi_mean | 0.0078 |
| psi_max | 0.0062 |

## 7. LLM Diagnostic Assistant

A separate instruction dataset was created using Adaption's dataset generation platform.

- Original dataset: 1,000 monitoring prompts
- Training method: Supervised Fine-Tuning
- Base model: Qwen/Qwen3.5-2B
- Fine-tuning method: LoRA
- Training rows reported for the run: 801

The assistant produces structured diagnostic responses including drift type, degradation status, severity, evidence, explanation, and recommended actions.

## 8. Limitations

- The monitoring dataset is synthetic.
- Labels are derived from simulated relationships between monitoring metrics and future performance drop.
- The evaluation does not establish generalization to real production systems.
- Independent time-based and scenario-seed validation remains future work.
- The LLM evaluation currently favors the base model over the adapted model, indicating that further fine-tuning improvements are needed.

## 9. Future Work

- Validate using real production monitoring datasets.
- Add temporal and independent scenario-based evaluation.
- Improve instruction dataset quality.
- Refine LLM fine-tuning and diagnostic evaluation.
- Integrate monitoring alerts and dashboards.
