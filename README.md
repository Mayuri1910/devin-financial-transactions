# Financial Transaction Anomaly Detection

Rule-based anomaly detection for financial transactions using **pandas** only — no heavy ML libraries required.

## Overview

This project analyses a dataset of 100 financial transactions (`data/Example1.csv`) and flags suspicious patterns on a per-customer basis. The dataset follows the [PaySim](https://www.kaggle.com/ntnu-testimon/paysim1) schema with columns such as `step` (time step), `type`, `amount`, originator/destination account IDs, balances, and ground-truth fraud labels (`isFraud`, `isFlaggedFraud`).

> **Note:** The `isFraud` column is available as ground truth for comparison, but the detection rules operate independently of it.

## Detection Rules

| # | Rule | Description |
|---|------|-------------|
| 1 | **Repeated High-Value Transactions** | Flags transactions where `amount > mean + 2*std` for the customer, provided there are 2+ such transactions. Single-transaction customers use the global 95th-percentile threshold. |
| 2 | **Transfer followed by Cash-Out** | Flags a `TRANSFER` immediately followed by a `CASH_OUT` in a customer's transaction sequence. |
| 3 | **Transfer-Transfer-Cash-Out Sequence** | Flags two consecutive `TRANSFER`s followed by a `CASH_OUT`. |
| 4 | **Sudden Amount Spike** | Flags a transaction whose amount exceeds 3x the rolling average of the previous 3 transactions. |
| 5 | **Sudden Transaction Type Change** | Flags a transaction when its type differs from the previous one and that previous type was repeated 3+ times consecutively. |
| 6 | **Multiple Transactions in Short Time Window** | Flags all transactions for a customer who has 3+ transactions within the same time step. |

## Quick Start

```bash
pip install -r requirements.txt
python anomaly_detection.py
```

## Output Files

| File | Description |
|------|-------------|
| `output/transaction_anomalies.csv` | Transaction-level results with columns: `customer_id`, `timestamp`, `type`, `amount`, `anomaly_flag`, `anomaly_types`, `reasons`. |
| `output/customer_anomaly_summary.csv` | Customer-level summary with columns: `customer_id`, `total_transactions`, `anomalous_transactions`, `anomaly_types`, `transaction_sequence`. |

## Project Structure

```
.
├── anomaly_detection.py          # Main detection script
├── data/
│   └── Example1.csv              # Input transaction data (100 rows)
├── output/
│   ├── .gitkeep
│   ├── transaction_anomalies.csv # Generated transaction-level output
│   └── customer_anomaly_summary.csv # Generated customer-level summary
├── requirements.txt              # Python dependencies (pandas)
└── README.md
```

## Dependencies

- Python 3.8+
- pandas

Only `pandas` is used to keep resource (ACU) usage minimal. No scikit-learn, TensorFlow, or other heavy ML libraries are required.
