"""
Data loading utilities for the MIT-BIH Noise Stress Test Database (nstdb)
and its clean ground-truth counterparts from the MIT-BIH Arrhythmia Database (mitdb).
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import wfdb


DEFAULT_RAW_DIR = Path("data/raw")
NSTDB_NAME = "nstdb"
MITDB_NAME = "mitdb"


@dataclass(frozen=True)
class ECGPair:
    """
    Container for an aligned clean/noisy ECG segment.
    """

    record_name: str
    clean_record_name: str
    fs: float
    channel_name: str
    start_sec: float
    clean: np.ndarray
    noisy: np.ndarray

    @property
    def time(self) -> np.ndarray:
        """
        Time axis in seconds relative to the start of the record.
        """
        return self.start_sec + np.arange(self.clean.size, dtype=np.float64) / self.fs


def _ensure_record_downloaded(
    record_name: str,
    pn_dir: str,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> Path:
    """
    Download a PhysioNet record (.hea and .dat) locally if not already cached.
    """
    db_dir = raw_dir / pn_dir
    db_dir.mkdir(parents=True, exist_ok=True)

    hea_path = db_dir / f"{record_name}.hea"
    dat_path = db_dir / f"{record_name}.dat"

    if not (hea_path.exists() and dat_path.exists()):
        files = [f"{record_name}.hea", f"{record_name}.dat"]
        wfdb.dl_files(pn_dir, dl_dir=str(db_dir), files=files)

    return db_dir / record_name


def _infer_clean_record_name(noisy_record: str) -> str:
    """
    Map an nstdb record name (e.g., '118e06', '119e_6') to its mitdb base ('118', '119').
    """
    if "e" not in noisy_record:
        raise ValueError(
            f"Expected an nstdb noisy record name like '118e06', got '{noisy_record}'."
        )
    return noisy_record.split("e", maxsplit=1)[0]


def load_ecg_pair(
    noisy_record: str = "118e06",
    start_sec: float = 300.0,
    duration_sec: float = 10.0,
    channel: int = 0,
    raw_dir: Path = DEFAULT_RAW_DIR,
) -> ECGPair:
    """
    Load an aligned pair of clean (mitdb) and noisy (nstdb) ECG segments.

    Note: In the MIT-BIH Noise Stress Test Database, noise is introduced starting
    at 300 seconds (5 minutes) in alternating 2-minute noisy / 2-minute clean intervals.

    Parameters
    ----------
    noisy_record : str
        Record identifier in nstdb (e.g., '118e24', '118e12', '118e06', '118e00', '118e_6').
    start_sec : float
        Start time in seconds (default: 300.0, where the first noisy segment begins).
    duration_sec : float
        Segment duration in seconds.
    channel : int
        Lead index to extract (0 is typically MLII).
    raw_dir : Path
        Local directory for caching PhysioNet files.

    Returns
    -------
    ECGPair
        Dataclass containing clean and noisy 1D numpy arrays and metadata.
    """
    clean_record = _infer_clean_record_name(noisy_record)

    noisy_path = _ensure_record_downloaded(noisy_record, NSTDB_NAME, raw_dir)
    clean_path = _ensure_record_downloaded(clean_record, MITDB_NAME, raw_dir)

    header = wfdb.rdheader(str(noisy_path))
    fs = float(header.fs)
    sampfrom = int(round(start_sec * fs))
    sampto = int(round((start_sec + duration_sec) * fs))

    noisy_rec = wfdb.rdrecord(str(noisy_path), sampfrom=sampfrom, sampto=sampto, channels=[channel])
    clean_rec = wfdb.rdrecord(str(clean_path), sampfrom=sampfrom, sampto=sampto, channels=[channel])

    noisy_sig = np.asarray(noisy_rec.p_signal[:, 0], dtype=np.float64)
    clean_sig = np.asarray(clean_rec.p_signal[:, 0], dtype=np.float64)

    channel_name = noisy_rec.sig_name[0] if noisy_rec.sig_name else f"ch{channel}"

    return ECGPair(
        record_name=noisy_record,
        clean_record_name=clean_record,
        fs=fs,
        channel_name=channel_name,
        start_sec=start_sec,
        clean=clean_sig,
        noisy=noisy_sig,
    )

