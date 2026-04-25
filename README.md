# Network Congestion Control System
An ML-based approach to dynamic queue management in point-to-point networks.

## Overview
This project addresses network congestion by replacing traditional static methods (Tail-Drop/RED) with a **Decision Tree classifier**. The system proactively predicts congestion states and dynamically scales buffer capacity to minimize packet loss and end-to-end latency.

## Project Files
- **final_complete.py**: The primary Python script for data preprocessing, model training, and congestion prediction.
- **network congetion ml report.pdf**: The full technical report detailing the mathematical background, simulation setup, and performance analysis.

## Tech Stack
- **Language:** Python
- **Libraries:** Scikit-learn, Pandas, NumPy
- **Concepts:** Machine Learning (Decision Trees), Computer Networks, Queue Management

## Key Results
- Proactively predicted congestion based on arrival and service rates.
- Significantly outperformed traditional techniques in trace-driven network simulations.
