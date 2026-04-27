# LLM Serving Inference Framework

## Author

Sochimazuru Kenneth Onyeneke  
MSc Machine Vision & Artificial Intelligence  
Paris-Saclay University

---

## Overview

This project presents a lightweight LLM serving simulator combined with a machine learning surrogate model for predicting inference latency, throughput, utilization, and deployment cost under different workloads.

The framework is designed for rapid experimentation in LLM infrastructure planning without requiring expensive GPU clusters.

The system models:

- Request arrivals  
- Queueing delays  
- Scheduling strategies  
- Dynamic batching  
- Multi-GPU routing  
- Prefill / Decode execution stages  
- KV cache behavior  
- Memory pressure effects  
- Paged memory concepts  

A Gradient Boosted Tree surrogate model was trained on simulator-generated scenarios to provide near-instant performance estimation and configuration recommendations.

---

## Final Pipeline

Simulator → Dataset Generation → Feature Engineering → ML Training → Hold-Out Validation → Dashboard Optimization

---

## Final Validated Results

| Metric | Value |
|--------|-------|
| Test Rows | 286 |
| MAE | 13.69 sec |
| RMSE | 61.76 sec |
| MAPE | 26.49% |
| Robust MAPE | 26.49% |

### Model Notes

- Primary production model: Queue-Aware Predictor
- Secondary model: No-Queue Predictor (exploratory only)
- Final models were trained using cleaned labels and engineered systems features.

---

## Main Features

### Simulator

- Multi-GPU serving environment  
- FIFO scheduling engine  
- Queue simulation  
- Batch execution logic  
- Workload scenario generation  

### ML Predictor

- Fast latency estimation  
- Throughput estimation  
- GPU recommender  
- Batch optimizer  
- Queue-aware predictions  

### Dashboard

- Interactive Streamlit dashboard  
- Cost per request estimation  
- GPU cost optimizer  
- SLA recommendation system  
- Real-time what-if analysis  
- Beginner-friendly controls and summaries  

---

## Use Cases

- LLM infrastructure capacity planning  
- GPU cost optimization  
- SLA feasibility checks  
- Serving scenario comparison  
- Fast inference what-if simulations  

---

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Dashboard

```bash
streamlit run dashboard.py
```
## Project Structure
```
llm-inference-engine/
│── simulator/
│── models/
│── results/
│── dashboard.py
│── README.md
│── requirements.txt
```