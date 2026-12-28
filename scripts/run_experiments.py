"""
Run regularization sweeps comparing 1D Total Variation (BV) denoising against
Tikhonov (L2) and Butterworth baselines on MIT-BIH Noise Stress Test ECG data.

Reports both unconstrained (SNR-optimal) and clinically constrained optima
(maximizing SNR subject to R-peak amplitude retention within [85%, 115%]).
"""

import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import load_ecg_pair
from src.filters.baselines import butterworth_lowpass, remove_baseline_wander, tikhonov_denoise
from src.filters.tv_condat import tv_denoise_condat
from src.metrics.clinical import evaluate_clinical
from src.metrics.functional import evaluate_functional


CLINICAL_RETENTION_MIN = 85.0
CLINICAL_RETENTION_MAX = 115.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TV vs. L2 ECG denoising experiments.")
    parser.add_argument("--record", type=str, default="118e06", help="nstdb record (e.g., 118e06)")
    parser.add_argument("--start", type=float, default=300.0, help="Start time in seconds")
    parser.add_argument("--duration", type=float, default=10.0, help="Duration in seconds")
    parser.add_argument("--fig-dir", type=Path, default=Path("report/figures"), help="Figures directory")
    parser.add_argument(
        "--csv-out",
        type=Path,
        default=Path("data/processed/sweep_results.csv"),
        help="CSV output path for sweep metrics",
    )
    return parser.parse_args()


def _record_row(method: str, param: float, clean: np.ndarray, est: np.ndarray, fs: float) -> dict:
    func = evaluate_functional(clean, est, fs=fs)
    clin = evaluate_clinical(clean, est, fs=fs)
    return {
        "method": method,
        "param": param,
        "snr_db": func.snr_db,
        "l1_error": func.l1_error,
        "l2_error": func.l2_error,
        "linf_error": func.linf_error,
        "tv_estimate": func.tv_estimate,
        "tv_reference": func.tv_reference,
        "r_peak_retention_pct": clin.r_peak_retention_pct,
        "r_peak_mae_mv": clin.r_peak_mae_mv,
        "n_peaks": clin.n_peaks,
    }


def _select_clinical_optimum(
    rows: list[dict],
    min_ret: float = CLINICAL_RETENTION_MIN,
    max_ret: float = CLINICAL_RETENTION_MAX,
) -> dict:
    """Select the highest-SNR row whose R-peak retention lies within [min_ret, max_ret]."""
    feasible = [
        r for r in rows
        if min_ret <= r["r_peak_retention_pct"] <= max_ret
    ]
    if feasible:
        return max(feasible, key=lambda r: r["snr_db"])
    # Fallback: closest to 100% retention if no parameter satisfies the band
    return min(rows, key=lambda r: abs(r["r_peak_retention_pct"] - 100.0))


def _save_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _print_summary(labeled_rows: list[tuple[str, dict]]) -> None:
    header = (
        f"{'Method':<24} {'Param':>8} {'SNR (dB)':>9} {'L1':>8} "
        f"{'L2':>8} {'L_inf':>8} {'TV':>8} {'R-Ret (%)':>10}"
    )
    print("\n" + header)
    print("-" * len(header))
    for label, r in labeled_rows:
        print(
            f"{label:<24} {r['param']:>8.4f} {r['snr_db']:>9.2f} "
            f"{r['l1_error']:>8.4f} {r['l2_error']:>8.4f} {r['linf_error']:>8.4f} "
            f"{r['tv_estimate']:>8.2f} {r['r_peak_retention_pct']:>10.2f}"
        )
    print()


def _plot_waveforms(
    time: np.ndarray,
    clean: np.ndarray,
    noisy: np.ndarray,
    clin_tv: np.ndarray,
    clin_tikh: np.ndarray,
    tv_lam: float,
    tikh_alpha: float,
    out_path: Path,
    zoom_sec: float = 3.0,
) -> None:
    mask = time <= (time[0] + zoom_sec)
    fig, axes = plt.subplots(3, 1, figsize=(12, 7.5), sharex=True, sharey=True)

    axes[0].plot(time[mask], noisy[mask], color="tab:red", alpha=0.65, lw=0.9, label="Noisy (HPF)")
    axes[0].plot(time[mask], clean[mask], color="black", lw=1.1, label="Clean Ground Truth")
    axes[0].set_title("Baseline-Corrected Noisy vs. Clean ECG")
    axes[0].legend(loc="upper right")

    axes[1].plot(time[mask], clean[mask], color="black", lw=1.0, alpha=0.5, label="Clean")
    axes[1].plot(
        time[mask],
        clin_tikh[mask],
        color="tab:orange",
        lw=1.2,
        label=f"Tikhonov L2 (clinical opt, alpha={tikh_alpha:.2f})",
    )
    axes[1].set_title("Tikhonov (L2) Reconstruction (Clinically Constrained)")
    axes[1].legend(loc="upper right")

    axes[2].plot(time[mask], clean[mask], color="black", lw=1.0, alpha=0.5, label="Clean")
    axes[2].plot(
        time[mask],
        clin_tv[mask],
        color="tab:blue",
        lw=1.2,
        label=f"TV Condat (clinical opt, lambda={tv_lam:.3f})",
    )
    axes[2].set_title("Total Variation (BV) Reconstruction (Clinically Constrained)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(loc="upper right")

    for ax in axes:
        ax.set_ylabel("mV")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_tradeoffs(tv_rows: list[dict], tikh_rows: list[dict], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    axes[0].plot(
        [r["linf_error"] for r in tv_rows],
        [r["snr_db"] for r in tv_rows],
        "o-",
        color="tab:blue",
        ms=4,
        label="TV (BV)",
    )
    axes[0].plot(
        [r["linf_error"] for r in tikh_rows],
        [r["snr_db"] for r in tikh_rows],
        "s--",
        color="tab:orange",
        ms=4,
        label="Tikhonov (L2)",
    )
    axes[0].set_xlabel("Worst-Case Error ||e||_inf (mV)")
    axes[0].set_ylabel("SNR (dB)")
    axes[0].set_title("SNR vs. L-infinity Error")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    axes[1].axvspan(
        CLINICAL_RETENTION_MIN,
        CLINICAL_RETENTION_MAX,
        color="tab:green",
        alpha=0.12,
        label=f"Clinical Target ({CLINICAL_RETENTION_MIN:.0f}%-{CLINICAL_RETENTION_MAX:.0f}%)",
    )
    axes[1].plot(
        [r["r_peak_retention_pct"] for r in tv_rows],
        [r["snr_db"] for r in tv_rows],
        "o-",
        color="tab:blue",
        ms=4,
        label="TV (BV)",
    )
    axes[1].plot(
        [r["r_peak_retention_pct"] for r in tikh_rows],
        [r["snr_db"] for r in tikh_rows],
        "s--",
        color="tab:orange",
        ms=4,
        label="Tikhonov (L2)",
    )
    axes[1].set_xlabel("R-Peak Amplitude Retention (%)")
    axes[1].set_ylabel("SNR (dB)")
    axes[1].set_title("SNR vs. Clinical R-Peak Preservation")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    pair = load_ecg_pair(
        noisy_record=args.record,
        start_sec=args.start,
        duration_sec=args.duration,
    )

    # Remove low-frequency baseline wander (< 0.5 Hz) from both signals
    clean = remove_baseline_wander(pair.clean, fs=pair.fs, cutoff_hz=0.5)
    noisy = remove_baseline_wander(pair.noisy, fs=pair.fs, cutoff_hz=0.5)

    all_rows: list[dict] = []
    noisy_row = _record_row("noisy_hpf", 0.0, clean, noisy, pair.fs)
    all_rows.append(noisy_row)

    butter_est = butterworth_lowpass(noisy, fs=pair.fs, cutoff_hz=40.0)
    butter_row = _record_row("butterworth_40Hz", 40.0, clean, butter_est, pair.fs)
    all_rows.append(butter_row)

    # Sweep TV (Condat)
    tv_rows: list[dict] = []
    for lam in np.logspace(-3, 0.7, 30):
        est = tv_denoise_condat(noisy, lam=float(lam))
        row = _record_row("tv_condat", float(lam), clean, est, pair.fs)
        tv_rows.append(row)
        all_rows.append(row)

    # Sweep Tikhonov (L2)
    tikh_rows: list[dict] = []
    for alpha in np.logspace(-2, 2.5, 30):
        est = tikhonov_denoise(noisy, alpha=float(alpha))
        row = _record_row("tikhonov_l2", float(alpha), clean, est, pair.fs)
        tikh_rows.append(row)
        all_rows.append(row)

    best_tv_snr = max(tv_rows, key=lambda r: r["snr_db"])
    best_tv_clin = _select_clinical_optimum(tv_rows)
    best_tikh_snr = max(tikh_rows, key=lambda r: r["snr_db"])
    best_tikh_clin = _select_clinical_optimum(tikh_rows)

    _save_csv(all_rows, args.csv_out)
    _print_summary([
        ("noisy_hpf", noisy_row),
        ("butterworth_40Hz", butter_row),
        ("tikhonov_l2 (best SNR)", best_tikh_snr),
        ("tikhonov_l2 (clinical)", best_tikh_clin),
        ("tv_condat (best SNR)", best_tv_snr),
        ("tv_condat (clinical)", best_tv_clin),
    ])

    clin_tv_sig = tv_denoise_condat(noisy, lam=best_tv_clin["param"])
    clin_tikh_sig = tikhonov_denoise(noisy, alpha=best_tikh_clin["param"])

    args.fig_dir.mkdir(parents=True, exist_ok=True)
    _plot_waveforms(
        time=pair.time,
        clean=clean,
        noisy=noisy,
        clin_tv=clin_tv_sig,
        clin_tikh=clin_tikh_sig,
        tv_lam=best_tv_clin["param"],
        tikh_alpha=best_tikh_clin["param"],
        out_path=args.fig_dir / f"waveforms_{args.record}.png",
    )
    _plot_tradeoffs(
        tv_rows=tv_rows,
        tikh_rows=tikh_rows,
        out_path=args.fig_dir / f"tradeoffs_{args.record}.png",
    )
    print(f"Saved sweep CSV to {args.csv_out}")
    print(f"Saved figures to {args.fig_dir}/")


if __name__ == "__main__":
    main()
