"""Recall@k vs catalog size N — the artifact that proves the accuracy claim.

For each target N: wipe distractors, seed hard-negative distractors up to N (real
tools kept), then measure retrieval recall@k over the gold set. Emits results.csv
and recall_curve.png. Retrieval recall is measured INDEPENDENTLY of the planner,
so this is the ceiling the rest of the system inherits.

  python -m eval.run_eval --sizes 50 500 5000 --ks 1 5 10 20
"""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from app.db import connect  # noqa: E402
from app.distractors import generate  # noqa: E402
from app.onboarding import persist_bulk  # noqa: E402
from app.retrieval import retrieve  # noqa: E402

ROOT = Path(__file__).resolve().parent


def _real_count() -> int:
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT count(*) AS c FROM tools WHERE vendor IN ('paypal','system')")
        return cur.fetchone()["c"]


def _reset_distractors(target_n: int):
    real = _real_count()
    with connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM tools WHERE vendor LIKE 'vendor_%'")
    need = max(0, target_n - real)
    if need:
        persist_bulk(generate(need))


def _gold():
    with connect() as conn, conn.cursor() as cur:
        cur.execute("SELECT utterance, expected_tool_ids FROM eval_gold")
        return cur.fetchall()


def recall_at(gold, ks: list[int]) -> dict[int, float]:
    max_k = max(ks)
    totals = {k: 0.0 for k in ks}
    for row in gold:
        expected = set(row["expected_tool_ids"])
        if not expected:
            continue
        rr = retrieve(row["utterance"], k=max_k)
        ranked = [c.tool_id for c in rr.candidates]
        for k in ks:
            hit = expected & set(ranked[:k])
            totals[k] += len(hit) / len(expected)
    n = len(gold)
    return {k: round(totals[k] / n, 4) for k in ks}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 500])
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10, 20])
    args = ap.parse_args()

    gold = _gold()
    if not gold:
        raise SystemExit("No gold set. Run: python -m scripts.seed first.")

    rows = []
    for n in sorted(args.sizes):
        _reset_distractors(n)
        with connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*) AS c FROM tools")
            actual = cur.fetchone()["c"]
        rec = recall_at(gold, args.ks)
        print(f"N={actual:>5}  " + "  ".join(f"recall@{k}={rec[k]:.3f}" for k in args.ks))
        rows.append((actual, rec))

    # CSV
    csv_path = ROOT / "results.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N"] + [f"recall@{k}" for k in args.ks])
        for actual, rec in rows:
            w.writerow([actual] + [rec[k] for k in args.ks])
    print(f"wrote {csv_path}")

    # Plot
    plt.figure(figsize=(7, 5))
    for k in args.ks:
        plt.plot([r[0] for r in rows], [r[1][k] for r in rows], marker="o", label=f"recall@{k}")
    plt.xscale("log")
    plt.xlabel("catalog size N (log)")
    plt.ylabel("recall")
    plt.ylim(0, 1.02)
    plt.title("Retrieval recall@k vs catalog size")
    plt.legend()
    plt.grid(True, alpha=0.3)
    png = ROOT / "recall_curve.png"
    plt.savefig(png, dpi=120, bbox_inches="tight")
    print(f"wrote {png}")


if __name__ == "__main__":
    main()
