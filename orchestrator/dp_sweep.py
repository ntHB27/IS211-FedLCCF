"""
Differential Privacy sweep for Fed-LCCF: privacy / utility trade-off.

Answers the brief's "Data Leakage" question with numbers:
  "If the server knows the item factors (V) and gradients, can it infer user behaviour?"

An honest-but-curious server tries to infer WHICH movies a cinema's customers rated
(membership inference), through the two things a cinema uploads every round:

  Leak 1 - item factors V_k : rows of unrated movies barely move during local training,
           so score_i = ||V_k[i] - V_sent[i]|| separates rated from unrated movies.
  Leak 2 - item counts n_k  : score_i = uploaded count of movie i.

Attack quality is reported as ROC-AUC (0.5 = random guess, 1.0 = perfect inference).
For counts we also report the AUC on the sensitive case only: movies rated by just
1-2 customers vs. movies rated by nobody (where one person's behaviour is exposed).

Part A sweeps the Gaussian noise sigma on V (count noise off).
Part B fixes sigma and sweeps the count noise tau.
Uploads are dense (all 1682 rows): sparse uploads list rated movie ids explicitly.

Usage (from repo root):
  python -m orchestrator.dp_sweep
  python -m orchestrator.dp_sweep --sigmas 0 0.05 0.1 --taus 0 2 5 --seeds 42 43 44
"""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from client_ml.local_mf import DEFAULT_NUM_ITEMS  # noqa: E402
from cloud_server.aggregator import FederatedAggregator  # noqa: E402
from orchestrator.benchmark import (  # noqa: E402
    DEFAULT_BENCHMARK_GAMMA,
    DEFAULT_EPOCHS,
    BenchmarkRunner,
)

logger = logging.getLogger("dp_sweep")

DEFAULT_SIGMAS = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5]
DEFAULT_TAUS = [0.0, 1.0, 2.0, 5.0, 10.0]
DEFAULT_FIXED_SIGMA = 0.05
DEFAULT_SEEDS = [42, 43, 44]


# ------------------------------------------------------------------ attack helpers
def roc_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """ROC-AUC via the Mann-Whitney U statistic (ties get average rank)."""
    labels = labels.astype(bool)
    n_pos, n_neg = int(labels.sum()), int((~labels).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    s = scores[order]
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return float((ranks[labels].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def membership_attack(
    runner: BenchmarkRunner,
    sigma: float,
    tau: float,
    seed: int,
    client_id: int,
    dp_clip_norm: float | None = 1.0,
) -> Dict[str, float]:
    """
    Simulate round 2 with the real client export path and let the server guess which
    movies `client_id` has ratings for, from the payload that client uploads.
    """
    models = runner._init_client_models(
        shared_init_factors=runner._create_shared_seed_factors(),
        dp_noise_sigma=sigma,
        dp_clip_norm=dp_clip_norm if sigma > 0.0 else None,
        dp_count_sigma=tau,
        use_biases=runner.use_biases,
        lambda_anchor=runner.lambda_anchor,
        enable_user_community_bias=runner.enable_user_community_bias,
        fedprox_mu=runner.fedprox_mu,
        lr_decay=runner.lr_decay,
    )
    aggregator = FederatedAggregator(
        num_items=DEFAULT_NUM_ITEMS,
        latent_dim=runner.latent_dim,
        gamma=runner.gamma,
        gamma_decay=runner.gamma_decay,
        random_state=seed,
        init_scale=runner.init_scale,
        bias_gamma=runner.bias_gamma,
        leiden_objective=runner.leiden_objective,
        leiden_resolution=runner.leiden_resolution,
        leiden_iterations=runner.leiden_iterations,
        recluster_interval=runner.recluster_interval,
        total_rounds=runner.rounds,
        server_optimizer=runner.server_optimizer,
        server_lr=runner.server_lr,
        server_momentum=runner.server_momentum,
    )
    uploads = {}
    for cid in range(1, 5):
        u, i, r = runner._cached_samples[cid]
        models[cid].fit(u, i, r, epochs=runner.epochs, shuffle=True, round_num=1)
        uploads[cid] = models[cid].get_upload_payload_dict(round_num=1, client_id=cid, sparse=False)
    v_sent = aggregator.aggregate_round(1, uploads)
    raw_fac = aggregator.get_training_factors(1)
    t_fac = raw_fac if raw_fac is not None else v_sent
    t_bias = aggregator.get_training_biases(1)

    target = models[client_id]
    target.set_item_factors(t_fac)
    if runner.use_biases and t_bias is not None:
        target.set_item_biases(t_bias)
    target.set_proximal_reference(t_fac, t_bias if runner.use_biases else None)
    u, i, r = runner._cached_samples[client_id]
    target.fit(u, i, r, epochs=runner.epochs, shuffle=True, round_num=2)
    payload = target.get_upload_payload_dict(round_num=2, client_id=client_id, sparse=False)

    true_counts = target.get_interaction_counts().astype(np.int64)
    rated = true_counts > 0
    v_score = np.linalg.norm(np.asarray(payload["item_factors"], dtype=np.float32) - t_fac, axis=1)
    c_score = np.asarray(payload["item_counts"], dtype=np.float64)
    sensitive = (true_counts == 0) | (true_counts <= 2)  # nobody vs. only 1-2 customers
    return {
        "auc_v": roc_auc(v_score, rated),
        "auc_counts": roc_auc(c_score, rated),
        "auc_counts_rare": roc_auc(c_score[sensitive], rated[sensitive]),
    }


# ------------------------------------------------------------------ experiment
def fed_run(runner: BenchmarkRunner, sigma: float, tau: float, seed: int, attack_client: int, part: str) -> Dict:
    t0 = time.time()
    clip = 1.0 if sigma > 0.0 else None
    last = runner.run_scenario_fed_lccf(
        dp_noise_sigma=sigma,
        dp_clip_norm=clip,
        dp_count_sigma=tau,
        sparse_upload=False,
        record_telemetry=False,
    )[-1]
    atk = membership_attack(runner, sigma, tau, seed, attack_client, dp_clip_norm=1.0)
    row = {"part": part, "seed": seed, "sigma": sigma, "tau": tau,
           "global_rmse": last["global_rmse"], "client_4_rmse": last["client_4_rmse"],
           **atk, "seconds": round(time.time() - t0, 2)}
    logger.info("[%s] seed=%d sigma=%.3f tau=%.1f  global=%.4f c4=%.4f  AUC V=%.3f counts=%.3f rare=%.3f",
                part, seed, sigma, tau, row["global_rmse"], row["client_4_rmse"],
                row["auc_v"], row["auc_counts"], row["auc_counts_rare"])
    return row


def run_sweep(sigmas, taus, fixed_sigma, seeds, rounds, epochs, gamma, attack_client) -> List[Dict]:
    rows: List[Dict] = []
    for seed in seeds:
        runner = BenchmarkRunner(rounds=rounds, epochs_per_round=epochs, gamma=gamma, seed=seed)
        for name, rec in (("Local Only", runner.run_scenario_local_only()[-1]),
                          ("Vanilla FedAvg", runner.run_scenario_vanilla_fedavg()[-1])):
            rows.append({"part": name, "seed": seed, "sigma": "", "tau": "",
                         "global_rmse": rec["global_rmse"], "client_4_rmse": rec["client_4_rmse"],
                         "auc_v": "", "auc_counts": "", "auc_counts_rare": "", "seconds": ""})
        for sigma in sigmas:
            rows.append(fed_run(runner, sigma, 0.0, seed, attack_client, "A"))
        for tau in taus:
            rows.append(fed_run(runner, fixed_sigma, tau, seed, attack_client, "B"))
    return rows


METRICS = ["global_rmse", "client_4_rmse", "auc_v", "auc_counts", "auc_counts_rare"]


def summarize(rows: List[Dict], sigmas, taus, fixed_sigma) -> List[Dict]:
    groups = [("Local Only", lambda r: r["part"] == "Local Only", "", ""),
              ("Vanilla FedAvg", lambda r: r["part"] == "Vanilla FedAvg", "", "")]
    groups += [(f"A: sigma={s}", (lambda s: lambda r: r["part"] == "A" and r["sigma"] == s)(s), s, 0.0) for s in sigmas]
    groups += [(f"B: sigma={fixed_sigma}, tau={t}", (lambda t: lambda r: r["part"] == "B" and r["tau"] == t)(t), fixed_sigma, t) for t in taus]
    out = []
    for name, pred, s, t in groups:
        grp = [r for r in rows if pred(r)]
        rec = {"setting": name, "sigma": s, "tau": t}
        for k in METRICS:
            vals = [float(r[k]) for r in grp if r[k] != ""]
            rec[f"{k}_mean"] = round(float(np.mean(vals)), 4) if vals else ""
            rec[f"{k}_std"] = round(float(np.std(vals)), 4) if vals else ""
        out.append(rec)
    return out


def plot(summary: List[Dict], path: Path) -> None:
    local = next(s for s in summary if s["setting"] == "Local Only")
    part_a = [s for s in summary if s["setting"].startswith("A:")]
    part_b = [s for s in summary if s["setting"].startswith("B:")]

    def series(ax, recs, key, label, color, xs):
        m = np.array([r[f"{key}_mean"] for r in recs], dtype=float)
        sd = np.array([r[f"{key}_std"] for r in recs], dtype=float)
        ax.errorbar(xs, m, yerr=sd, marker="o", capsize=3, color=color, label=label)

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9), dpi=150)
    xa = np.arange(len(part_a)); xb = np.arange(len(part_b))
    la = [str(r["sigma"]) for r in part_a]; lb = [str(r["tau"]) for r in part_b]

    for ax, recs, xs, lbl, xlabel, title in (
        (axes[0, 0], part_a, xa, la, "Nhiễu trên V: σ", "A. Độ chính xác theo nhiễu trên V"),
        (axes[1, 0], part_b, xb, lb, f"Nhiễu trên số lượt xem: τ  (σ = {part_b[0]['sigma']})", "B. Độ chính xác theo nhiễu trên số lượt xem"),
    ):
        series(ax, recs, "global_rmse", "Fed-LCCF · Global", "#1f5fa8", xs)
        series(ax, recs, "client_4_rmse", "Fed-LCCF · Rạp 4 (7%)", "#d9822b", xs)
        ax.axhline(local["global_rmse_mean"], color="#1f5fa8", ls="--", lw=1, alpha=0.7, label="Local Only · Global")
        ax.axhline(local["client_4_rmse_mean"], color="#d9822b", ls="--", lw=1, alpha=0.7, label="Local Only · Rạp 4")
        ax.set_xticks(xs, lbl); ax.set_xlabel(xlabel); ax.set_ylabel("RMSE (thấp hơn = tốt hơn)")
        ax.set_title(title); ax.grid(alpha=0.3); ax.legend(fontsize=8)

    for ax, recs, xs, lbl, xlabel, title, keys in (
        (axes[0, 1], part_a, xa, la, "Nhiễu trên V: σ", "A. Server đoán rạp có phim nào (qua V)",
         [("auc_v", "Tấn công qua V", "#2e7d4f"), ("auc_counts", "Tấn công qua số lượt xem (chưa nhiễu)", "#b23b3b")]),
        (axes[1, 1], part_b, xb, lb, "Nhiễu trên số lượt xem: τ", "B. Server đoán rạp có phim nào (qua số lượt xem)",
         [("auc_counts", "Mọi phim", "#b23b3b"), ("auc_counts_rare", "Phim chỉ 1–2 người xem", "#7b3fa0"),
          ("auc_v", "Qua V (σ cố định)", "#2e7d4f")]),
    ):
        for key, label, color in keys:
            series(ax, recs, key, label, color, xs)
        ax.axhline(0.5, color="gray", ls=":", lw=1, label="Đoán ngẫu nhiên (0.5)")
        ax.set_ylim(0.4, 1.03); ax.set_xticks(xs, lbl); ax.set_xlabel(xlabel)
        ax.set_ylabel("AUC tấn công (cao hơn = lộ nhiều hơn)"); ax.set_title(title)
        ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower left")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Fed-LCCF Differential Privacy sweep")
    p.add_argument("--sigmas", type=float, nargs="+", default=DEFAULT_SIGMAS, help="Noise on V (part A)")
    p.add_argument("--taus", type=float, nargs="+", default=DEFAULT_TAUS, help="Noise on item counts (part B)")
    p.add_argument("--fixed-sigma", type=float, default=DEFAULT_FIXED_SIGMA, help="V noise used in part B")
    p.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    p.add_argument("--rounds", type=int, default=20)
    p.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    p.add_argument("--gamma", type=float, default=DEFAULT_BENCHMARK_GAMMA)
    p.add_argument("--attack-client", type=int, default=4, choices=[1, 2, 3, 4])
    p.add_argument("--output-csv", type=str, default=str(_ROOT / "dp_sweep_results.csv"))
    p.add_argument("--output-summary", type=str, default=str(_ROOT / "dp_sweep_summary.csv"))
    p.add_argument("--output-plot", type=str, default=str(_ROOT / "dp_sweep_plot.png"))
    args = p.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    for noisy in ("fedlccf", "benchmark", "orchestrator.benchmark", "cloud_server", "client_ml", "leiden"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    sigmas = [float(s) for s in args.sigmas]
    taus = [float(t) for t in args.taus]
    rows = run_sweep(sigmas, taus, args.fixed_sigma, args.seeds, args.rounds, args.epochs, args.gamma, args.attack_client)
    summary = summarize(rows, sigmas, taus, args.fixed_sigma)

    for path, data in [(args.output_csv, rows), (args.output_summary, summary)]:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
    plot(summary, Path(args.output_plot))

    def cell(s, k, nd):
        return "-" if s[f"{k}_mean"] == "" else f"{s[k + '_mean']:.{nd}f}"

    print(f"\n=== DP sweep (mean over seeds {args.seeds}, attacked cinema = {args.attack_client}) ===")
    print(f"{'setting':30s} {'global':>7s} {'rạp4':>7s} {'AUC V':>7s} {'AUC cnt':>8s} {'AUC rare':>9s}")
    for s in summary:
        print(f"{s['setting']:30s} {cell(s,'global_rmse',4):>7s} {cell(s,'client_4_rmse',4):>7s} "
              f"{cell(s,'auc_v',3):>7s} {cell(s,'auc_counts',3):>8s} {cell(s,'auc_counts_rare',3):>9s}")
    print(f"\nSaved: {args.output_csv}\n       {args.output_summary}\n       {args.output_plot}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
