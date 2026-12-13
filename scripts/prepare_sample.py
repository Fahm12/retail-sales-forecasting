#!/usr/bin/env python3
"""Build the anonymised sample dataset from the private .xls exports.

Usage:
    python scripts/prepare_sample.py --raw-dir /path/to/exports \
        --out-dir data/sample --private-dir data/private
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsf.data import build_sample  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-dir", required=True, help="directory holding the six .xls exports")
    ap.add_argument("--out-dir", default="data/sample")
    ap.add_argument("--private-dir", default=None, help="where to keep the SKU mapping (never committed)")
    ap.add_argument("--min-active-days", type=int, default=8)
    ap.add_argument("--sample-skus", type=int, default=60)
    args = ap.parse_args()
    stats = build_sample(args.raw_dir, args.out_dir,
                         min_active_days=args.min_active_days,
                         n_sample_skus=args.sample_skus,
                         private_dir=args.private_dir)
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
