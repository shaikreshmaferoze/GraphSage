from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


SYNTHETIC_COLUMNS = [
    "transaction_id",
    "timestamp",
    "customer_id",
    "card_id",
    "device_id",
    "merchant_id",
    "amount",
    "hour",
    "day_of_week",
    "account_age_days",
    "prior_declines",
    "velocity_1h",
    "country",
    "channel",
    "transaction_type",
    "is_fraud",
]


def generate_synthetic_transactions(
    n_transactions: int = 5_000,
    fraud_rate: float = 0.045,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate demo transaction data with realistic identifier sharing.

    Fraud rows are intentionally more likely to reuse a small set of cards and devices.
    That creates graph structure the GraphSAGE model can learn from.
    """
    if n_transactions < 100:
        raise ValueError("n_transactions must be at least 100 for a useful graph.")
    if not 0.0 < fraud_rate < 0.5:
        raise ValueError("fraud_rate must be between 0 and 0.5.")

    rng = np.random.default_rng(seed)
    n_customers = max(80, n_transactions // 12)
    n_merchants = max(50, n_transactions // 35)

    customer_idx = rng.integers(0, n_customers, size=n_transactions)
    card_slot = rng.integers(0, 3, size=n_transactions)
    device_slot = rng.integers(0, 2, size=n_transactions)

    card_ids = np.array([f"card_{cust:05d}_{slot}" for cust, slot in zip(customer_idx, card_slot)])
    device_ids = np.array(
        [f"device_{cust:05d}_{slot}" for cust, slot in zip(customer_idx, device_slot)]
    )

    is_fraud = rng.random(n_transactions) < fraud_rate
    fraud_idx = np.where(is_fraud)[0]

    compromised_cards = np.array([f"compromised_card_{i:03d}" for i in range(18)])
    mule_devices = np.array([f"mule_device_{i:03d}" for i in range(24)])
    if fraud_idx.size:
        card_ids[fraud_idx] = rng.choice(compromised_cards, size=fraud_idx.size, replace=True)
        device_ids[fraud_idx] = rng.choice(mule_devices, size=fraud_idx.size, replace=True)

    start = pd.Timestamp("2025-01-01")
    minute_offsets = np.sort(rng.integers(0, 60 * 24 * 45, size=n_transactions))
    timestamps = start + pd.to_timedelta(minute_offsets, unit="m")

    amount = rng.lognormal(mean=3.45, sigma=0.75, size=n_transactions)
    amount[is_fraud] *= rng.uniform(2.0, 6.0, size=is_fraud.sum())
    amount = np.round(amount, 2)

    account_age_days = rng.gamma(shape=6.0, scale=80.0, size=n_transactions).astype(int)
    account_age_days[is_fraud] = rng.gamma(shape=2.0, scale=35.0, size=is_fraud.sum()).astype(int)

    prior_declines = rng.poisson(lam=0.25, size=n_transactions)
    prior_declines[is_fraud] += rng.poisson(lam=2.5, size=is_fraud.sum())

    velocity_1h = rng.poisson(lam=1.2, size=n_transactions)
    velocity_1h[is_fraud] += rng.poisson(lam=5.0, size=is_fraud.sum())

    merchant_ids = np.array([f"merchant_{i:04d}" for i in rng.integers(0, n_merchants, n_transactions)])
    if fraud_idx.size:
        risky_merchants = np.array([f"merchant_risky_{i:03d}" for i in range(14)])
        merchant_ids[fraud_idx] = rng.choice(risky_merchants, size=fraud_idx.size, replace=True)

    countries = rng.choice(
        ["US", "CA", "GB", "IN", "DE", "SG", "BR"],
        size=n_transactions,
        p=[0.63, 0.08, 0.08, 0.07, 0.06, 0.04, 0.04],
    )
    if fraud_idx.size:
        countries[fraud_idx] = rng.choice(
            ["US", "BR", "SG", "NG", "RU"],
            size=fraud_idx.size,
            p=[0.30, 0.23, 0.18, 0.16, 0.13],
        )

    channels = rng.choice(["pos", "web", "mobile"], size=n_transactions, p=[0.50, 0.30, 0.20])
    if fraud_idx.size:
        channels[fraud_idx] = rng.choice(
            ["web", "mobile", "pos"], size=fraud_idx.size, p=[0.56, 0.36, 0.08]
        )

    transaction_types = rng.choice(
        ["purchase", "cash_advance", "transfer"],
        size=n_transactions,
        p=[0.88, 0.04, 0.08],
    )
    if fraud_idx.size:
        transaction_types[fraud_idx] = rng.choice(
            ["purchase", "cash_advance", "transfer"],
            size=fraud_idx.size,
            p=[0.46, 0.24, 0.30],
        )

    df = pd.DataFrame(
        {
            "transaction_id": [f"txn_{i:07d}" for i in range(n_transactions)],
            "timestamp": timestamps,
            "customer_id": [f"customer_{i:05d}" for i in customer_idx],
            "card_id": card_ids,
            "device_id": device_ids,
            "merchant_id": merchant_ids,
            "amount": amount,
            "hour": timestamps.hour,
            "day_of_week": timestamps.dayofweek,
            "account_age_days": account_age_days,
            "prior_declines": prior_declines,
            "velocity_1h": velocity_1h,
            "country": countries,
            "channel": channels,
            "transaction_type": transaction_types,
            "is_fraud": is_fraud.astype(int),
        }
    )

    return df[SYNTHETIC_COLUMNS]


def save_synthetic_transactions(
    output_path: str | Path,
    n_transactions: int = 5_000,
    fraud_rate: float = 0.045,
    seed: int = 42,
) -> Path:
    """Write a synthetic transaction CSV and return the path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_transactions(n_transactions, fraud_rate, seed)
    df.to_csv(path, index=False)
    return path
