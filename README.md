# LLM Serving Inference Framework

## Author

Sochimazuru Kenneth Onyeneke  
Msc Machine Vision & Artificial Intelligence  
Paris-Saclay University  

---

## Overview

This project develops a lightweight LLM serving simulator and machine learning surrogate model for predicting inference performance under different workloads.

The system models:

- Request arrivals  
- Queueing delays  
- Scheduling strategies  
- Dynamic batching  
- Multi-GPU routing  
- Prefill / Decode execution  
- KV cache behavior  
- Paged memory concepts  

A Gradient Boosted Tree surrogate was trained on simulator-generated data to provide fast latency prediction and resource recommendations.

---

## Final Pipeline

Simulator → Dataset Generation → ML Training → Validation → Dashboard Optimization

---

## Key Results

| Metric | Value |
|--------|-------|
| Hold-Out MAE | 11.50 |
| Hold-Out RMSE | 27.80 |
| Hold-Out MAPE | 34.20% |
| Robust MAPE | 42.19% |

---

## Main Features

### Simulator

- Multi GPU serving  
- FIFO scheduling  
- Queue simulation  
- Batch execution  

### ML Predictor

- Fast latency estimation  
- Throughput estimation  
- GPU recommender  
- Batch optimizer  

### Dashboard

- Interactive Streamlit dashboard  
- GPU cost optimizer  
- Live charts  
- SLA recommendation system  

---

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```
---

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