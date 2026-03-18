"""
Transaction-Level Fraud Risk Scoring System

Computes a risk score (0-100) for each transaction using deterministic,
rule-based scoring. Outputs a risk report CSV with scored transactions.
"""

import csv
from collections import defaultdict


# --- Configuration ---
INPUT_FILE = "data/Example1.csv"
OUTPUT_FILE = "risk_report.csv"

HIGH_RISK_TYPES = {"CASH_OUT", "TRANSFER"}
HIGH_AMOUNT_THRESHOLD = 10000

# Score weights (additive, capped at 100)
SCORE_HIGH_AMOUNT = 25
SCORE_HIGH_RISK_TYPE = 20
SCORE_NEW_DESTINATION = 15
SCORE_RAPID_TRANSACTION = 20
SCORE_HIGH_AMOUNT_THEN_CASHOUT = 20


def compute_risk_scores(input_path: str, output_path: str) -> None:
    """Read transactions, compute risk scores, and write the risk report."""

    # --- Pass 1: Read all transactions and build lookup structures ---
    transactions = []
    dest_account_first_seen = {}  # destination -> first transaction index
    customer_steps = defaultdict(list)  # customer -> list of (index, step)

    with open(input_path, newline="") as csvfile:
        reader = csv.DictReader(csvfile)
        for idx, row in enumerate(reader):
            txn = {
                "transaction_id": idx + 1,
                "customer_id": row["nameOrig"],
                "amount": float(row["amount"]),
                "type": row["type"],
                "destination_account": row["nameDest"],
                "step": int(row["step"]),
            }
            transactions.append(txn)

            # Track first occurrence of each destination account
            dest = txn["destination_account"]
            if dest not in dest_account_first_seen:
                dest_account_first_seen[dest] = idx

            # Group transactions by customer for rapid-sequence detection
            customer_steps[txn["customer_id"]].append(
                (idx, txn["step"])
            )

    # --- Pre-compute per-customer rapid transaction flags ---
    # A customer with 2+ transactions in the same step is flagged
    rapid_customers = set()
    for customer, step_list in customer_steps.items():
        step_counts = defaultdict(int)
        for _, step in step_list:
            step_counts[step] += 1
        if any(count >= 2 for count in step_counts.values()):
            rapid_customers.add(customer)

    # --- Pre-compute high-amount-then-cashout pattern ---
    # If a customer has a high-amount transaction followed by a CASH_OUT
    cashout_pattern_customers = set()
    for customer, step_list in customer_steps.items():
        txn_indices = [i for i, _ in step_list]
        has_high_amount = False
        for i in txn_indices:
            txn = transactions[i]
            if txn["amount"] > HIGH_AMOUNT_THRESHOLD:
                has_high_amount = True
            if has_high_amount and txn["type"] == "CASH_OUT":
                cashout_pattern_customers.add(customer)
                break

    # --- Pass 2: Score each transaction ---
    scored_transactions = []
    for txn in transactions:
        score = 0

        # Rule 1: High amount
        if txn["amount"] > HIGH_AMOUNT_THRESHOLD:
            score += SCORE_HIGH_AMOUNT

        # Rule 2: High-risk transaction type
        if txn["type"] in HIGH_RISK_TYPES:
            score += SCORE_HIGH_RISK_TYPE

        # Rule 3: New/unseen destination account (first time this dest appears)
        if dest_account_first_seen[txn["destination_account"]] == txn["transaction_id"] - 1:
            score += SCORE_NEW_DESTINATION

        # Rule 4: Rapid sequence from same customer
        if txn["customer_id"] in rapid_customers:
            score += SCORE_RAPID_TRANSACTION

        # Rule 5: High amount followed by cash-out pattern
        if txn["customer_id"] in cashout_pattern_customers:
            score += SCORE_HIGH_AMOUNT_THEN_CASHOUT

        # Cap at 100
        score = min(score, 100)

        # Assign risk category
        if score > 70:
            category = "HIGH"
        elif score >= 40:
            category = "MEDIUM"
        else:
            category = "LOW"

        scored_transactions.append({
            "transaction_id": txn["transaction_id"],
            "customer_id": txn["customer_id"],
            "amount": txn["amount"],
            "type": txn["type"],
            "destination_account": txn["destination_account"],
            "risk_score": score,
            "risk_category": category,
        })

    # --- Write output ---
    fieldnames = [
        "transaction_id", "customer_id", "amount", "type",
        "destination_account", "risk_score", "risk_category",
    ]
    with open(output_path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(scored_transactions)

    # Summary
    counts = defaultdict(int)
    for t in scored_transactions:
        counts[t["risk_category"]] += 1
    total = len(scored_transactions)
    print(f"Risk report written to {output_path}")
    print(f"Total transactions: {total}")
    print(f"  LOW:    {counts['LOW']}")
    print(f"  MEDIUM: {counts['MEDIUM']}")
    print(f"  HIGH:   {counts['HIGH']}")


if __name__ == "__main__":
    compute_risk_scores(INPUT_FILE, OUTPUT_FILE)
