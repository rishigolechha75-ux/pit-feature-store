"""Download and clean the UCI Online Retail II dataset.

Source: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C5CG6D -- licensed CC BY 4.0.

All transactions of a UK-based online retailer between 2009-12-01 and
2011-12-09 (1,067,371 line items). The file is downloaded at runtime into
``data/`` and never committed.

Cleaning rules (applied in :func:`clean`):

* drop rows without a ``Customer ID`` (guest checkouts cannot be keyed),
* drop cancellations (invoice numbers starting with ``C``) and rows with
  non-positive quantity or price (adjustments, write-offs),
* ``amount = Quantity * Price``; timestamps are treated as UTC seconds.
"""

from __future__ import annotations

import os
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
DATA_DIR = Path(os.environ.get("PITFS_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))


def download(data_dir: Path = DATA_DIR) -> Path:
    """Fetch the zip (about 45 MB) if absent and return the xlsx path."""
    data_dir.mkdir(parents=True, exist_ok=True)
    zpath = data_dir / "online_retail_ii.zip"
    xlsx = data_dir / "online_retail_II.xlsx"
    if not xlsx.exists():
        if not zpath.exists():
            print(f"downloading {URL}")
            tmp = zpath.with_suffix(".part")
            urllib.request.urlretrieve(URL, tmp)
            tmp.rename(zpath)
        with zipfile.ZipFile(zpath) as zf:
            zf.extract("online_retail_II.xlsx", data_dir)
    return xlsx


def load_raw(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Raw line items from both sheets, cached as parquet after the first read."""
    cache = data_dir / "online_retail_raw.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    xlsx = download(data_dir)
    print("parsing xlsx (takes a minute or two the first time)")
    sheets = pd.read_excel(xlsx, sheet_name=None)
    df = pd.concat(sheets.values(), ignore_index=True)
    for c in ("Invoice", "StockCode", "Description"):
        df[c] = df[c].astype(str)
    df.to_parquet(cache)
    return df


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Return line-item events: ``entity, ts, invoice, amount, quantity, price``."""
    df = raw.dropna(subset=["Customer ID"])
    df = df[~df["Invoice"].astype(str).str.startswith("C")]
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
    out = pd.DataFrame(
        {
            "entity": df["Customer ID"].astype(np.int64).astype(str).to_numpy(),
            "ts": (pd.to_datetime(df["InvoiceDate"]).astype("int64") // 10**9).to_numpy(np.int64),
            "invoice": df["Invoice"].astype(str).to_numpy(),
            "amount": (df["Quantity"] * df["Price"]).to_numpy(np.float64),
            "quantity": df["Quantity"].to_numpy(np.float64),
            "price": df["Price"].to_numpy(np.float64),
        }
    )
    return out.sort_values(["ts", "invoice"], kind="stable").reset_index(drop=True)


def load_events(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Cleaned line-item events sorted by event time."""
    return clean(load_raw(data_dir))
