# ModelSentinel – AI-Powered Predictive Monitoring for ML Systems

ModelSentinel is an AI-powered predictive monitoring proof of concept designed to identify potential machine learning model degradation before it significantly impacts production performance.

It combines traditional machine learning, deep learning, and a fine-tuned Large Language Model (LLM) to analyze monitoring signals, detect abnormal behavior, explain potential issues, and recommend corrective actions.

## Project Overview

Machine learning models deployed in production can experience data drift, changes in prediction behavior, and performance degradation over time. ModelSentinel explores how predictive models and LLM-based diagnostics can help identify these issues proactively.

The system uses two complementary components:

1. **Predictive monitoring models:** Analyze numerical monitoring metrics and predict potential degradation.
2. **LLM diagnostic assistant:** Interprets monitoring scenarios, produces structured diagnostics, and recommends potential corrective actions.

## Architecture

```text
Production Monitoring Metrics
            |
            v
     Feature Extraction
            |
            v
   Predictive ML / DL Models
   |          |           |
Random     PyTorch     TensorFlow
Forest       MLP          MLP
   |          |           |
   +----------+-----------+
              |
              v
     Degradation Prediction
              
Monitoring Scenario
        |
        v
 Fine-tuned LLM Assistant
        |
        v
 Structured Diagnostics
        |
        v
 Explanation & Recommendations
```

## Monitoring Signals

The predictive models use the following features:

- PSI mean and maximum
- KS drift ratio
- Missing value rate
- Unseen category ratio
- Prediction entropy
- Mean prediction confidence
- P95 latency
- Error rate
- Sample count

## Dataset

The project uses two separate datasets.

### 1. Synthetic Monitoring Dataset

- 10,000 synthetic monitoring samples.
- 15 columns, including monitoring metrics, scenario labels, and target-related fields.
- Four simulated scenarios:
  - Healthy
  - Drift with degradation
  - Benign drift
  - Concept degradation
- Target: `degradation_next_window`.

The predictive models use monitoring features to classify whether degradation is expected in the simulated next window. Future outcome fields and scenario labels are excluded from model inputs.

### 2. Adaption Instruction Dataset

A separate instruction dataset containing 1,000 monitoring scenarios was created using Adaption's dataset generation platform.

The dataset contains two main columns:

- **Enhanced Prompt:** Monitoring scenario and diagnostic task.
- **Enhanced Completion:** Structured diagnostic response.

The completions include drift detection, drift type, degradation status, severity, evidence, explanation, and recommended actions.

Dataset: [Hugging Face Dataset](https://huggingface.co/datasets/charunisa/adaption-ml-monitoring-diagnostics)

## Models and Experiments

### Traditional Machine Learning

**Random Forest Classifier**
- 200 estimators
- Maximum depth: 10
- Minimum samples per leaf: 5
- Balanced class weights

### Deep Learning

Two neural network classifiers were developed and evaluated:

- PyTorch MLP
- TensorFlow MLP

Both use fully connected layers with ReLU activations and dropout.

### LLM Fine-tuning with Adaption

An LLM-based diagnostic assistant was fine-tuned using Adaption AutoScientist.

| Configuration | Value |
|---|---|
| Base model | Qwen/Qwen3.5-2B |
| Fine-tuning | Supervised Fine-Tuning (SFT) |
| Method | LoRA |
| LoRA rank | 16 |
| Epochs | 5 |
| Training data | 801 adapted rows |

The assistant generates structured monitoring diagnoses and recommended actions from natural-language monitoring scenarios.

Model: [Hugging Face Model](https://huggingface.co/charunisa/adaption_ml_monitoring_diagnostics)

## Experimental Results

The predictive models were evaluated on a held-out test split of the synthetic monitoring dataset.

| Model | Accuracy | ROC-AUC | PR-AUC |
|---|---:|---:|---:|
| Random Forest | 98% | 0.9901 | 0.9699 |
| PyTorch MLP | 98% | 0.9879 | 0.9595 |
| TensorFlow MLP | 98% | 0.9869 | 0.9598 |

**Important:** These results are from a synthetic dataset where labels were generated using simulated monitoring patterns. They demonstrate proof-of-concept performance and should not be interpreted as evidence of real-world production generalization.

The LLM fine-tuning experiment also included a base-versus-adapted evaluation. The current evaluation showed a higher win rate for the base model, so further dataset refinement and training experiments are needed.

## Technology Stack

- Python
- NumPy and Pandas
- Scikit-learn
- PyTorch
- TensorFlow / Keras
- Hugging Face
- Adaption AutoScientist
- Qwen 3.5 2B

## Future Improvements

- Validate against real-world production monitoring data.
- Introduce time-based evaluation and independent scenario-based testing.
- Improve LLM diagnostic quality through dataset refinement.
- Integrate monitoring pipelines and alerting.
- Build an end-to-end dashboard for monitoring and diagnosis.

## Project Links

- **GitHub:** https://github.com/Charuni10/ModelSentinel
- **Hugging Face Model:** https://huggingface.co/charunisa/adaption_ml_monitoring_diagnostics
- **Hugging Face Dataset:** https://huggingface.co/datasets/charunisa/adaption-ml-monitoring-diagnostics

---

*ModelSentinel is an experimental proof of concept exploring predictive monitoring and AI-assisted diagnostics for reliable machine learning systems.*
