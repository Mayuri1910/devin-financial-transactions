# Transaction-Level Fraud Risk Scoring System

A deterministic, rule-based fraud risk scorer that evaluates each transaction and assigns a risk score (0-100) and category.

## How to Run

```bash
python3 fraud_risk_scorer.py
```

Reads `data/Example1.csv` and outputs `risk_report.csv`.

## Risk Scoring Rules

Each rule adds points to the score (capped at 100):

| Rule | Condition | Points |
|------|-----------|--------|
| High Amount | `amount > 10,000` | +25 |
| High-Risk Type | `CASH_OUT` or `TRANSFER` | +20 |
| New Destination | First time this destination account appears in the dataset | +15 |
| Rapid Sequence | Customer has 2+ transactions in the same time step | +20 |
| High-Amount-then-CashOut | Customer has a high-amount txn followed by a `CASH_OUT` | +20 |

## Risk Categories

| Category | Score Range |
|----------|------------|
| LOW | 0 - 39 |
| MEDIUM | 40 - 70 |
| HIGH | 71 - 100 |

## Output Format

`risk_report.csv` contains:

```
transaction_id, customer_id, amount, type, destination_account, risk_score, risk_category
```

## Design Notes

- **No ML** — purely rule-based and deterministic.
- **Single read pass** — the dataset is read once; grouping and lookups are built during that pass. Scoring is a second linear pass over the in-memory data.
- **Efficient grouping** — `defaultdict` is used for customer-level aggregation (rapid-sequence detection, cashout-pattern detection) to avoid redundant iterations.
- **Standard library only** — no external dependencies required.
