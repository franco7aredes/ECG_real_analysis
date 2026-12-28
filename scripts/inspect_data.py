"""
CLI script to download, inspect, and plot a clean/noisy ECG pair from PhysioNet,
along with a quick preview of 1D Total Variation Denoising.
"""

import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import load_ecg_pair
from src.filters.tv_condat import total_variation, tv_denoise_condat


def compute_snr_db(clean: np.ndarray, test: np.ndarray) -> float:
    """
    Compute Signal-to-Noise Ratio (SNR) in decibels.
    """
    signal_power = float(np.sum(clean**2))
    noise_power = float(np.sum((clean - test) ** 2))
    if noise_power == 0.0:
        return float("inf")
    return 10.0 * np.log10(signal_power / noise_power)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect a PhysioNet nstdb ECG pair.")
    parser.add_argument("--record", type=str, default="118e06", help="nstdb record (e.g., 118e06)")
    parser.add_argument("--start", type=float, default=300.0, help="Start time in seconds")
    parser.add_argument("--duration", type=float, default=10.0, help="Duration in seconds")
    parser.add_argument("--lam", type=float, default=0.15, help="TV regularization lambda for preview")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("report/figures/inspect_preview.png"),
        help="Output figure path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pair = load_ecg_pair(
        noisy_record=args.record,
        start_sec=args.start,
        duration_sec=args.duration,
    )
    denoised = tv_denoise_condat(pair.noisy, lam=args.lam)

    print(f"Record:       {pair.record_name} (clean: {pair.clean_record_name})")
    print(f"Channel:      {pair.channel_name} | fs = {pair.fs:.1f} Hz | N = {pair.clean.size}")
    print(f"Window:       [{pair.start_sec:.1f}s, {pair.start_sec + args.duration:.1f}s]")
    print(f"TV(clean):    {total_variation(pair.clean):.3f}")
    print(f"TV(noisy):    {total_variation(pair.noisy):.3f}")
    print(f"TV(denoised): {total_variation(denoised):.3f}  (lambda={args.lam})")
    print(f"Input SNR:    {compute_snr_db(pair.clean, pair.noisy):.2f} dB")
    print(f"TV SNR:       {compute_snr_db(pair.clean, denoised):.2f} dB")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True, sharey=True)

    axes[0].plot(pair.time, pair.clean, color="black", linewidth=1.0)
    axes[0].set_title(f"Clean Ground Truth ({pair.clean_record_name}, {pair.channel_name})")
    axes[0].set_ylabel("mV")

    axes[1].plot(pair.time, pair.noisy, color="tab:red", linewidth=0.8, alpha=0.85)
    axes[1].set_title(f"Noisy Input ({pair.record_name}, SNR = {compute_snr_db(pair.clean, pair.noisy):.2f} dB)")
    axes[1].set_ylabel("mV")

    axes[2].plot(pair.time, denoised, color="tab:blue", linewidth=1.0)
    axes[2].set_title(f"TV Denoised (lambda = {args.lam}, SNR = {compute_snr_db(pair.clean, denoised):.2f} dB)")
    axes[2].set_ylabel("mV")
    axes[2].set_xlabel("Time (s)")

    for ax in axes:
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    plt.close(fig)
    print(f"Saved preview figure to {args.out}")


if __name__ == "__main__":
    main()
