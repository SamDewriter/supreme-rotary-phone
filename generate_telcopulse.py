#!/usr/bin/env python3
import argparse
import math
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

# pip install pandas pyarrow gcsfs


def log(msg: str):
    print(msg, flush=True)


def utc_now_iso():
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def ingest_date():
    return datetime.now(timezone.utc).date().isoformat()


def bronze_dir(bucket: str, dataset: str) -> str:
    return f"gs://{bucket}/telcopulse/bronze/{dataset}/ingest_date={ingest_date()}"


def make_subscribers(n_subs: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.integers(10_000_000_000, 99_999_999_999, size=n_subs, dtype=np.int64)
    return base.astype(str)


def gen_cdr(n_rows: int, subscribers: np.ndarray, start_dt: datetime, days: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sub = rng.choice(subscribers, size=n_rows, replace=True)

    seconds = rng.integers(0, days * 24 * 3600, size=n_rows, dtype=np.int64)
    call_start = pd.to_datetime(start_dt) + pd.to_timedelta(seconds, unit="s")

    jitter = rng.integers(0, 120, size=n_rows, dtype=np.int64)
    event_time = call_start + pd.to_timedelta(jitter, unit="s")

    call_duration = rng.gamma(shape=2.0, scale=60.0, size=n_rows).astype("float64")
    data_usage = rng.gamma(shape=1.8, scale=8.0, size=n_rows).astype("float64")

    mask_cd = rng.random(n_rows) < 0.05
    mask_du = rng.random(n_rows) < 0.08
    call_duration[mask_cd] = np.nan
    data_usage[mask_du] = np.nan

    df = pd.DataFrame({
        "subscriber_id": sub,
        "call_start_time": call_start,
        "event_time": event_time,
        "call_duration_sec": call_duration,
        "data_usage_mb": data_usage,
        "_ingested_at": utc_now_iso(),
        "source_file": "synthetic:cdr",
    })

    # Add 1% duplicates to exercise Spark window-dedupe
    dup_n = max(1, int(0.01 * n_rows))
    dup_idx = rng.choice(df.index, size=dup_n, replace=False)
    dups = df.loc[dup_idx].copy()
    dups["event_time"] = dups["event_time"] + pd.to_timedelta(rng.integers(1, 60, size=dup_n), unit="s")
    df = pd.concat([df, dups], ignore_index=True)

    return df


def gen_network(n_rows: int, subscribers: np.ndarray, start_dt: datetime, days: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sub = rng.choice(subscribers, size=n_rows, replace=True)

    seconds = rng.integers(0, days * 24 * 3600, size=n_rows, dtype=np.int64)
    kpi_time = pd.to_datetime(start_dt) + pd.to_timedelta(seconds, unit="s")

    rtt = np.clip(rng.normal(loc=80, scale=25, size=n_rows), 10, 400)
    loss = np.clip(rng.normal(loc=1.5, scale=1.2, size=n_rows), 0, 30)
    tp = np.clip(rng.normal(loc=12, scale=6, size=n_rows), 0.2, 150)

    return pd.DataFrame({
        "subscriber_id": sub,
        "kpi_time": kpi_time,
        "rtt_ms": rtt,
        "packet_loss_pct": loss,
        "throughput_mbps": tp,
        "_ingested_at": utc_now_iso(),
        "source_file": "synthetic:network_kpis",
    })


def gen_recharge(n_rows: int, subscribers: np.ndarray, start_dt: datetime, days: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sub = rng.choice(subscribers, size=n_rows, replace=True)

    seconds = rng.integers(0, days * 24 * 3600, size=n_rows, dtype=np.int64)
    recharge_time = pd.to_datetime(start_dt) + pd.to_timedelta(seconds, unit="s")

    amounts = rng.choice([100, 200, 500, 1000, 2000, 5000], size=n_rows,
                         p=[0.2, 0.2, 0.25, 0.2, 0.1, 0.05]).astype(float)

    bad_mask = rng.random(n_rows) < 0.01
    amount_str = amounts.astype(str)
    amount_str[bad_mask] = "N/A"

    return pd.DataFrame({
        "subscriber_id": sub,
        "recharge_time": recharge_time.astype(str),  # Spark will to_timestamp()
        "amount": amount_str,                        # Spark will cast double
        "_ingested_at": utc_now_iso(),
        "source_file": "synthetic:recharge",
    })


# ✅ Vectorized support (fast) – no Python loop
def gen_support_df(n_rows: int, subscribers: np.ndarray, start_dt: datetime, days: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    secs = rng.integers(0, days * 24 * 3600, size=n_rows, dtype=np.int64)
    created_at = (pd.to_datetime(start_dt) + pd.to_timedelta(secs, unit="s")).astype(str)

    sub = rng.choice(subscribers, size=n_rows, replace=True)
    resolution = np.clip(rng.gamma(shape=2.0, scale=30.0, size=n_rows), 1, 24 * 60)
    categories = rng.choice(["billing", "network", "sim", "vas", "device"], size=n_rows,
                            p=[0.25, 0.35, 0.15, 0.15, 0.10])

    return pd.DataFrame({
        "subscriber_id": sub.astype(str),
        "created_at": created_at.astype(str),
        "resolution_time_min": resolution.astype(float),
        "category": categories.astype(str),
        "_ingested_at": utc_now_iso(),
        "source_file": "synthetic:support",
    })


def write_parquet_sharded(df: pd.DataFrame, out_dir: str, shards: int):
    shards = max(1, shards)
    n = len(df)
    step = math.ceil(n / shards)

    for i in range(shards):
        chunk = df.iloc[i * step:(i + 1) * step]
        if chunk.empty:
            continue
        out_path = f"{out_dir}/part-{i:05d}.parquet"
        chunk.to_parquet(out_path, index=False)


def write_csv_sharded(df: pd.DataFrame, out_dir: str, shards: int):
    shards = max(1, shards)
    n = len(df)
    step = math.ceil(n / shards)

    for i in range(shards):
        chunk = df.iloc[i * step:(i + 1) * step]
        if chunk.empty:
            continue
        out_path = f"{out_dir}/part-{i:05d}.csv"
        chunk.to_csv(out_path, index=False)


def write_jsonl_sharded_df(df: pd.DataFrame, out_dir: str, shards: int):
    import gcsfs
    fs = gcsfs.GCSFileSystem()

    shards = max(1, shards)
    n = len(df)
    step = math.ceil(n / shards)

    for i in range(shards):
        chunk = df.iloc[i * step:(i + 1) * step]
        if chunk.empty:
            continue
        out_path = f"{out_dir}/part-{i:05d}.jsonl"
        jsonl = chunk.to_json(orient="records", lines=True)
        with fs.open(out_path, "wb") as f:
            f.write(jsonl.encode("utf-8"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", required=True)

    ap.add_argument("--subscribers", type=int, default=200_000)
    ap.add_argument("--days", type=int, default=30)

    ap.add_argument("--cdr_rows", type=int, default=2_000_000)
    ap.add_argument("--network_rows", type=int, default=600_000)
    ap.add_argument("--recharge_rows", type=int, default=400_000)
    ap.add_argument("--support_rows", type=int, default=50_000)

    ap.add_argument("--cdr_shards", type=int, default=20)
    ap.add_argument("--network_shards", type=int, default=10)
    ap.add_argument("--recharge_shards", type=int, default=10)
    ap.add_argument("--support_shards", type=int, default=5)

    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    t0 = time.time()
    log("Starting synthetic bronze generation...")

    start_dt = datetime.now(timezone.utc) - timedelta(days=args.days)

    log(f"Generating subscribers: {args.subscribers:,}")
    subs = make_subscribers(args.subscribers, seed=args.seed)
    log(f"Subscribers ready in {time.time() - t0:.1f}s")

    log(f"Generating CDR: {args.cdr_rows:,}")
    cdr = gen_cdr(args.cdr_rows, subs, start_dt, args.days, seed=args.seed + 1)
    log(f"CDR ready (rows={len(cdr):,}) in {time.time() - t0:.1f}s")

    log(f"Generating network_kpis: {args.network_rows:,}")
    network = gen_network(args.network_rows, subs, start_dt, args.days, seed=args.seed + 2)
    log(f"Network ready (rows={len(network):,}) in {time.time() - t0:.1f}s")

    log(f"Generating recharge: {args.recharge_rows:,}")
    recharge = gen_recharge(args.recharge_rows, subs, start_dt, args.days, seed=args.seed + 3)
    log(f"Recharge ready (rows={len(recharge):,}) in {time.time() - t0:.1f}s")

    log(f"Generating support: {args.support_rows:,}")
    support_df = gen_support_df(args.support_rows, subs, start_dt, args.days, seed=args.seed + 4)
    log(f"Support ready (rows={len(support_df):,}) in {time.time() - t0:.1f}s")

    cdr_out = bronze_dir(args.bucket, "cdr")
    network_out = bronze_dir(args.bucket, "network_kpis")
    recharge_out = bronze_dir(args.bucket, "recharge")
    support_out = bronze_dir(args.bucket, "support")

    log(f"Writing CDR parquet shards -> {cdr_out}")
    write_parquet_sharded(cdr, cdr_out, args.cdr_shards)
    log("✅ wrote cdr")

    log(f"Writing network parquet shards -> {network_out}")
    write_parquet_sharded(network, network_out, args.network_shards)
    log("✅ wrote network_kpis")

    log(f"Writing recharge csv shards -> {recharge_out}")
    write_csv_sharded(recharge, recharge_out, args.recharge_shards)
    log("✅ wrote recharge")

    log(f"Writing support jsonl shards -> {support_out}")
    write_jsonl_sharded_df(support_df, support_out, args.support_shards)
    log("✅ wrote support")

    log(f"\n🎉 Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()


# Example usage:
# python generate_telcopulse.py \
#   --bucket telcopulse_bucket \
#   --subscribers 20000 \
#   --days 7 \
#   --cdr_rows 200000 \
#   --network_rows 80000 \
#   --recharge_rows 60000 \
#   --support_rows 5000 \
#   --cdr_shards 4 \
#   --network_shards 2 \
#   --recharge_shards 2 \
#   --support_shards 1
