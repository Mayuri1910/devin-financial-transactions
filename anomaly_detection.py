"""
Rule-Based Anomaly Detection for Financial Transactions
========================================================

This script analyzes financial transaction data to detect anomalous patterns
using rule-based heuristics. It operates on a per-customer basis, examining
transaction sequences for suspicious behaviors commonly associated with fraud.

Detection Rules:
    1. Repeated High-Value Transactions
    2. TRANSFER followed by CASH_OUT
    3. TRANSFER -> TRANSFER -> CASH_OUT sequence
    4. Sudden Amount Spike (relative to rolling average)
    5. Sudden Transaction Type Change
    6. Multiple Transactions in Short Time Window

Only pandas is used (no heavy ML libraries) to keep resource usage minimal.

Outputs:
    - output/transaction_anomalies.csv   (transaction-level flags)
    - output/customer_anomaly_summary.csv (customer-level summary)
"""

import os

import pandas as pd


# ---------------------------------------------------------------------------
# Step 1: Load and preprocess
# ---------------------------------------------------------------------------

def load_and_preprocess(filepath: str) -> pd.DataFrame:
    """Load CSV data, rename columns, and sort by customer and timestamp."""
    df = pd.read_csv(filepath)
    df = df.rename(columns={"nameOrig": "customer_id", "step": "timestamp"})
    df = df.sort_values(by=["customer_id", "timestamp"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Step 2: Anomaly detection functions
# ---------------------------------------------------------------------------

def detect_repeated_high_value(df: pd.DataFrame) -> pd.Series:
    """
    Rule 1 - Repeated High-Value Transactions.

    For each customer, compute mean and std of transaction amounts.
    Flag transactions where amount > mean + 2*std AND the customer has
    at least 2 such transactions.  For customers with only 1 transaction,
    use a global threshold (95th percentile of all amounts).

    Returns a boolean Series aligned with *df* indicating flagged rows.
    """
    flagged = pd.Series(False, index=df.index)
    global_threshold = df["amount"].quantile(0.95)

    for customer_id, group in df.groupby("customer_id"):
        if len(group) == 1:
            # Single-transaction customer: use global threshold
            if group["amount"].iloc[0] > global_threshold:
                flagged.loc[group.index] = True
        else:
            mean_amt = group["amount"].mean()
            std_amt = group["amount"].std()
            high_value_mask = group["amount"] > (mean_amt + 2 * std_amt)
            # Only flag if there are 2+ high-value transactions
            if high_value_mask.sum() >= 2:
                flagged.loc[group.index[high_value_mask]] = True

    return flagged


def detect_transfer_cashout(df: pd.DataFrame) -> pd.Series:
    """
    Rule 2 - TRANSFER followed by CASH_OUT.

    For each customer's sorted transaction sequence, check if a TRANSFER
    is immediately followed by a CASH_OUT. Flag both transactions.

    Returns a boolean Series aligned with *df* indicating flagged rows.
    """
    flagged = pd.Series(False, index=df.index)

    for _, group in df.groupby("customer_id"):
        if len(group) < 2:
            continue
        types = group["type"].values
        indices = group.index.values
        for i in range(len(types) - 1):
            if types[i] == "TRANSFER" and types[i + 1] == "CASH_OUT":
                flagged.loc[indices[i]] = True
                flagged.loc[indices[i + 1]] = True

    return flagged


def detect_transfer_transfer_cashout(df: pd.DataFrame) -> pd.Series:
    """
    Rule 3 - TRANSFER -> TRANSFER -> CASH_OUT sequence.

    For each customer's sorted transaction sequence, check for two
    consecutive TRANSFERs followed by a CASH_OUT. Flag all three.

    Returns a boolean Series aligned with *df* indicating flagged rows.
    """
    flagged = pd.Series(False, index=df.index)

    for _, group in df.groupby("customer_id"):
        if len(group) < 3:
            continue
        types = group["type"].values
        indices = group.index.values
        for i in range(len(types) - 2):
            if (
                types[i] == "TRANSFER"
                and types[i + 1] == "TRANSFER"
                and types[i + 2] == "CASH_OUT"
            ):
                flagged.loc[indices[i]] = True
                flagged.loc[indices[i + 1]] = True
                flagged.loc[indices[i + 2]] = True

    return flagged


def detect_sudden_spike(df: pd.DataFrame) -> pd.Series:
    """
    Rule 4 - Sudden Amount Spike.

    For each transaction, compare its amount to the customer's rolling
    average of the previous 3 transactions. If amount > 3 * rolling_avg,
    flag it.  The first transaction for a customer cannot be flagged by
    this rule (no history).

    Returns a boolean Series aligned with *df* indicating flagged rows.
    """
    flagged = pd.Series(False, index=df.index)

    for _, group in df.groupby("customer_id"):
        if len(group) < 2:
            continue
        amounts = group["amount"].values
        indices = group.index.values
        for i in range(1, len(amounts)):
            # Rolling average of up to the previous 3 transactions
            start = max(0, i - 3)
            rolling_avg = amounts[start:i].mean()
            if rolling_avg > 0 and amounts[i] > 3 * rolling_avg:
                flagged.loc[indices[i]] = True

    return flagged


def detect_sudden_type_change(df: pd.DataFrame) -> pd.Series:
    """
    Rule 5 - Sudden Transaction Type Change.

    If a customer's transaction type changes from the previous transaction
    AND the previous type was repeated 3+ times consecutively, flag the
    new (changed) transaction.

    Returns a boolean Series aligned with *df* indicating flagged rows.
    """
    flagged = pd.Series(False, index=df.index)

    for _, group in df.groupby("customer_id"):
        if len(group) < 4:
            # Need at least 4 transactions (3 repeated + 1 changed)
            continue
        types = group["type"].values
        indices = group.index.values
        for i in range(1, len(types)):
            if types[i] != types[i - 1]:
                # Count how many consecutive times the previous type appeared
                consecutive_count = 0
                for j in range(i - 1, -1, -1):
                    if types[j] == types[i - 1]:
                        consecutive_count += 1
                    else:
                        break
                if consecutive_count >= 3:
                    flagged.loc[indices[i]] = True

    return flagged


def detect_short_time_window(df: pd.DataFrame) -> pd.Series:
    """
    Rule 6 - Multiple Transactions in Short Time Window.

    If a customer has 3+ transactions within the same timestamp (step),
    flag all of them.

    Returns a boolean Series aligned with *df* indicating flagged rows.
    """
    flagged = pd.Series(False, index=df.index)

    for _, group in df.groupby("customer_id"):
        # Count transactions per timestamp for this customer
        ts_counts = group.groupby("timestamp").size()
        busy_timestamps = ts_counts[ts_counts >= 3].index
        if len(busy_timestamps) > 0:
            mask = group["timestamp"].isin(busy_timestamps)
            flagged.loc[group.index[mask]] = True

    return flagged


# ---------------------------------------------------------------------------
# Step 3 & 4: Build output and save
# ---------------------------------------------------------------------------

def build_transaction_output(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run all detection rules and build transaction-level output.

    Columns: customer_id, timestamp, type, amount, anomaly_flag,
             anomaly_types, reasons
    """
    # Map rule names to detection functions and their reason strings
    rules = [
        ("Repeated High-Value Transactions", detect_repeated_high_value),
        ("Transfer followed by Cash-Out", detect_transfer_cashout),
        ("Transfer-Transfer-Cash-Out Sequence", detect_transfer_transfer_cashout),
        ("Sudden Amount Spike", detect_sudden_spike),
        ("Sudden Transaction Type Change", detect_sudden_type_change),
        ("Multiple Transactions in Short Time Window", detect_short_time_window),
    ]

    # Run each rule and store results
    rule_flags = {}
    for reason, func in rules:
        rule_flags[reason] = func(df)

    # Combine into output columns
    anomaly_flag = pd.Series(False, index=df.index)
    anomaly_types_list = [[] for _ in range(len(df))]
    reasons_list = [[] for _ in range(len(df))]

    for reason, flags in rule_flags.items():
        for idx in df.index:
            if flags.loc[idx]:
                anomaly_flag.loc[idx] = True
                anomaly_types_list[idx].append(reason)
                reasons_list[idx].append(reason)

    result = df[["customer_id", "timestamp", "type", "amount"]].copy()
    result["anomaly_flag"] = anomaly_flag
    result["anomaly_types"] = [", ".join(types) if types else "" for types in anomaly_types_list]
    result["reasons"] = [", ".join(r) if r else "" for r in reasons_list]

    return result


def build_customer_summary(df: pd.DataFrame, transaction_output: pd.DataFrame) -> pd.DataFrame:
    """
    Build customer-level anomaly summary.

    Columns: customer_id, total_transactions, anomalous_transactions,
             anomaly_types, transaction_sequence
    """
    summaries = []

    for customer_id, group in df.groupby("customer_id"):
        txn_indices = group.index
        txn_out = transaction_output.loc[txn_indices]

        total = len(group)
        anomalous = int(txn_out["anomaly_flag"].sum())

        # Collect unique anomaly types for this customer
        all_types = set()
        for types_str in txn_out["anomaly_types"]:
            if types_str:
                for t in types_str.split(", "):
                    all_types.add(t)

        # Build transaction sequence string
        sequence = " -> ".join(group["type"].values)

        summaries.append(
            {
                "customer_id": customer_id,
                "total_transactions": total,
                "anomalous_transactions": anomalous,
                "anomaly_types": ", ".join(sorted(all_types)) if all_types else "",
                "transaction_sequence": sequence,
            }
        )

    return pd.DataFrame(summaries)


def main() -> None:
    """Load data, run anomaly detection, save results, and print summary."""
    # Load and preprocess
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "Example1.csv")
    df = load_and_preprocess(data_path)

    print(f"Loaded {len(df)} transactions from {len(df['customer_id'].unique())} customers.\n")

    # Build outputs
    transaction_output = build_transaction_output(df)
    customer_summary = build_customer_summary(df, transaction_output)

    # Ensure output directory exists
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
    os.makedirs(output_dir, exist_ok=True)

    # Save CSVs
    txn_path = os.path.join(output_dir, "transaction_anomalies.csv")
    cust_path = os.path.join(output_dir, "customer_anomaly_summary.csv")
    transaction_output.to_csv(txn_path, index=False)
    customer_summary.to_csv(cust_path, index=False)

    # Print summary
    total_anomalous = int(transaction_output["anomaly_flag"].sum())
    customers_with_anomalies = int(
        customer_summary[customer_summary["anomalous_transactions"] > 0].shape[0]
    )

    print("=" * 60)
    print("ANOMALY DETECTION SUMMARY")
    print("=" * 60)
    print(f"Total transactions analysed : {len(df)}")
    print(f"Anomalous transactions      : {total_anomalous}")
    print(f"Customers with anomalies    : {customers_with_anomalies}")
    print(f"Total customers             : {len(customer_summary)}")
    print("=" * 60)

    # Breakdown by rule
    print("\nAnomalies by rule:")
    all_reasons = transaction_output.loc[
        transaction_output["anomaly_flag"], "anomaly_types"
    ]
    reason_counts: dict[str, int] = {}
    for reasons_str in all_reasons:
        for reason in reasons_str.split(", "):
            reason = reason.strip()
            if reason:
                reason_counts[reason] = reason_counts.get(reason, 0) + 1
    for reason, count in sorted(reason_counts.items(), key=lambda x: -x[1]):
        print(f"  - {reason}: {count}")

    print(f"\nResults saved to:\n  {txn_path}\n  {cust_path}")


if __name__ == "__main__":
    main()
