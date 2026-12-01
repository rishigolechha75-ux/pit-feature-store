import numpy as np
import pandas as pd
import pytest


def make_retail_like(n_customers=60, seed=0, start="2010-01-01", days=500):
    """Synthetic line items shaped like the cleaned Online Retail II events."""
    rng = np.random.default_rng(seed)
    t0 = int(pd.Timestamp(start).timestamp())
    rows = []
    inv = 0
    for c in range(n_customers):
        rate = rng.uniform(0.01, 0.2)  # invoices per day
        t = t0 + int(rng.integers(0, 30 * 86400))
        while t < t0 + days * 86400:
            inv += 1
            for _ in range(int(rng.integers(1, 6))):
                q = float(rng.integers(1, 20))
                p = float(np.round(rng.uniform(0.5, 10), 2))
                rows.append((str(10000 + c), t, f"I{inv}", q * p, q, p))
            t += int(rng.exponential(86400 / rate))
    df = pd.DataFrame(rows, columns=["entity", "ts", "invoice", "amount", "quantity", "price"])
    return df.sort_values(["ts", "invoice"], kind="stable").reset_index(drop=True)


@pytest.fixture(scope="session")
def retail_like():
    return make_retail_like()
