from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import copy
import gc
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from src.models.base_model import BaseModel
    from src.models.deep import BERTClassifier

CUSTOM_FAMILIES = [
    ("lr", "cBoW", "LR / cBoW"),
    ("lr", "cTF-IDF", "LR / cTF-IDF"),
    ("linear_svm", "cBoW", "SVM / cBoW"),
    ("linear_svm", "cTF-IDF", "SVM / cTF-IDF"),
]

MODE_TO_YAML_KEY = {
    "max_acc": "threshold_max",
    "one_se": "threshold_one_se",
}

FROZEN_TOKEN_TYPE = "tokens_lower"
FROZEN_Z = 1.0


def _get_psutil():
    try:
        import psutil

        return psutil
    except ImportError:
        return None


def _split_chunks(items: list[str], n_chunks: int) -> list[list[str]]:
    n = len(items)
    n_chunks = max(1, min(n_chunks, n))
    base, rem = divmod(n, n_chunks)
    chunks: list[list[str]] = []
    start = 0
    for i in range(n_chunks):
        end = start + base + (1 if i < rem else 0)
        chunks.append(items[start:end])
        start = end
    return chunks


def _default_workers() -> int:
    psutil = _get_psutil()
    if psutil is not None:
        phys = psutil.cpu_count(logical=False)
        if phys:
            return max(1, int(phys))
    return max(1, (os.cpu_count() or 2) - 1)


def prune_vectorizer(vec, z_keep_indices):
    """Prune CountVectorizer vocabulary to z_keep_indices (fail-fast, bit-exact)."""
    import numpy as np

    if hasattr(vec, "idf_"):
        raise TypeError("Expected CountVectorizer (without idf_), got TfidfVectorizer.")

    vocab = getattr(vec, "vocabulary_", None)
    if not isinstance(vocab, dict) or not vocab:
        raise ValueError("Vectorizer has no fitted vocabulary_ dict.")
    if z_keep_indices is None:
        raise ValueError("z_keep_indices is None — expected Z-pruning mask or indices.")

    idx_arr = np.asarray(z_keep_indices)
    keep_cols = (
        np.flatnonzero(idx_arr)
        if idx_arr.dtype == bool
        else idx_arr.astype(np.int64, copy=False)
    )
    if len(keep_cols) == 0:
        raise ValueError("z_keep_indices is empty.")

    old_to_new = {int(old_i): new_i for new_i, old_i in enumerate(keep_cols)}
    if len(old_to_new) != len(keep_cols):
        raise ValueError("Duplicate indices detected in z_keep_indices.")

    new_vocab = {
        term: old_to_new[old_i]
        for term, old_i in vocab.items()
        if old_i in old_to_new
    }
    if len(new_vocab) != len(keep_cols):
        raise ValueError(
            f"Pruned vocabulary size ({len(new_vocab)}) != z_keep_indices size ({len(keep_cols)})."
        )

    pruned = copy.copy(vec)
    pruned.vocabulary_ = new_vocab
    if hasattr(pruned, "stop_words_"):
        pruned.stop_words_ = set()
    return pruned


# =============================================================================
# Resource & timing helpers
# =============================================================================


def _sync_cuda() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _dir_or_files_size_mb(paths: list[Path]) -> float:
    total_bytes = 0
    for path in paths:
        if path.is_dir():
            total_bytes += sum(
                f.stat().st_size for f in path.rglob("*") if f.is_file()
            )
        elif path.is_file():
            total_bytes += path.stat().st_size
    return total_bytes / (1024.0 ** 2)


def get_hardware_metadata(
    bert_batch_size: int,
    n_workers: int,
    mp_method: str,
    nvml_available: bool,
    rapl_available: bool,
) -> dict:
    import torch

    psutil = _get_psutil()
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count_logical": psutil.cpu_count(logical=True) if psutil else None,
        "cpu_count_physical": psutil.cpu_count(logical=False) if psutil else None,
        "ram_total_gb": (
            round(psutil.virtual_memory().total / (1024.0 ** 3), 2)
            if psutil
            else None
        ),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "bert_batch_size": bert_batch_size,
        "classical_workers": n_workers,
        "mp_start_method": mp_method,
        "gpu_energy_sensor": "NVIDIA NVML (50 Hz trapezoidal)" if nvml_available else None,
        "cpu_energy_sensor": "Windows EMI RAPL_Package0_PKG (hardware cumulative)" if rapl_available else None,
    }


class ResourceMonitor:
    """Measure wall time, total CPU time, peak RSS/PSS (10 Hz), VRAM, and CPU+GPU Wh (50 Hz)."""

    def __init__(self, poll_interval: float = 0.02, mem_every: int = 5) -> None:
        from src.utils.energy_monitor import EnergySampler

        self.poll_interval = poll_interval
        self.mem_every = max(1, mem_every)  # 5 * 0.02s = 10 Hz for RSS/PSS
        self._psutil = _get_psutil()
        self._proc = self._psutil.Process() if self._psutil else None
        self._energy = EnergySampler()
        self._exclude_pids = self._energy.excluded_pids
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        self.start_rss_mb = 0.0
        self.peak_rss_mb = 0.0
        self.peak_pss_mb = 0.0
        self.wall_s = 0.0
        self.cpu_s = 0.0
        self.peak_vram_alloc_mb = 0.0
        self.peak_vram_reserved_mb = 0.0
        self.cpu_energy_wh = 0.0
        self.gpu_energy_wh = 0.0
        self.total_energy_wh = 0.0

    def _process_tree(self) -> list:
        if self._proc is None:
            return []
        try:
            children = [
                p
                for p in self._proc.children(recursive=True)
                if p.pid not in self._exclude_pids
            ]
            return [self._proc] + children
        except self._psutil.Error:
            return [self._proc]

    def _total_mem_mb(self) -> tuple[float, float]:
        total_rss = 0.0
        total_pss = 0.0
        for p in self._process_tree():
            try:
                mi = p.memory_full_info()
                total_rss += mi.rss
                total_pss += getattr(mi, "pss", mi.rss)
            except (self._psutil.NoSuchProcess, self._psutil.AccessDenied):
                pass
            except Exception:
                try:
                    rss = p.memory_info().rss
                    total_rss += rss
                    total_pss += rss
                except (self._psutil.NoSuchProcess, self._psutil.AccessDenied):
                    pass
        scale = 1024.0 ** 2
        return total_rss / scale, total_pss / scale

    def _total_cpu_s(self) -> float:
        if self._proc is None:
            return time.process_time()
        total = 0.0
        for p in self._process_tree():
            try:
                ct = p.cpu_times()
                total += ct.user + ct.system
            except (self._psutil.NoSuchProcess, self._psutil.AccessDenied):
                pass
        return total

    def _poll_loop(self) -> None:
        tick = 0
        while not self._stop.is_set():
            self._energy.sample_gpu()
            if self._proc is not None and (tick % self.mem_every == 0):
                rss_mb, pss_mb = self._total_mem_mb()
                if rss_mb > self.peak_rss_mb:
                    self.peak_rss_mb = rss_mb
                if pss_mb > self.peak_pss_mb:
                    self.peak_pss_mb = pss_mb
            tick += 1
            self._stop.wait(self.poll_interval)

    def __enter__(self) -> "ResourceMonitor":
        import torch

        _sync_cuda()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        if self._proc is not None:
            rss_mb, pss_mb = self._total_mem_mb()
            self.start_rss_mb = rss_mb
            self.peak_rss_mb = rss_mb
            self.peak_pss_mb = pss_mb

        self._energy.start()
        self._stop.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()

        self._t_cpu0 = self._total_cpu_s()
        self._t_wall0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        import torch

        _sync_cuda()
        self.wall_s = time.perf_counter() - self._t_wall0
        self.cpu_s = max(0.0, self._total_cpu_s() - self._t_cpu0)

        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=1.0)

        self._energy.stop()
        self.cpu_energy_wh = self._energy.cpu_wh
        self.gpu_energy_wh = self._energy.gpu_wh
        self.total_energy_wh = self._energy.total_wh

        if self._proc is not None:
            rss_mb, pss_mb = self._total_mem_mb()
            self.peak_rss_mb = max(self.peak_rss_mb, rss_mb)
            self.peak_pss_mb = max(self.peak_pss_mb, pss_mb)

        if torch.cuda.is_available():
            self.peak_vram_alloc_mb = (
                torch.cuda.max_memory_allocated() / (1024.0 ** 2)
            )
            self.peak_vram_reserved_mb = (
                torch.cuda.max_memory_reserved() / (1024.0 ** 2)
            )


def summarize_samples(values: list[float]) -> dict:
    import numpy as np

    arr = np.asarray(values, dtype=np.float64)
    sorted_arr = np.sort(arr)
    trimmed = sorted_arr[1:-1] if len(sorted_arr) >= 3 else sorted_arr
    q25, q50, q75 = np.percentile(arr, [25, 50, 75])

    return {
        "trimmed_mean": float(np.mean(trimmed)),
        "trimmed_std": float(np.std(trimmed, ddof=1)) if len(trimmed) > 1 else 0.0,
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        "median": float(q50),
        "iqr": float(q75 - q25),
        "min": float(sorted_arr[0]),
        "max": float(sorted_arr[-1]),
    }


# =============================================================================
# Model & config loaders
# =============================================================================


def _matches_run(cfg: dict, short_name: str, seed: int) -> bool:
    return (
        cfg.get("dataset") == short_name
        and cfg.get("seed") is not None
        and int(cfg["seed"]) == seed
    )


def load_cascade_config_yaml(short_name: str) -> dict:
    import yaml
    from src.utils.paths import PROJECT_ROOT

    config_path = PROJECT_ROOT / "configs" / short_name / "cascade.yaml"
    if not config_path.exists():
        raise FileNotFoundError(
            f"Missing cascade config: {config_path}. Run cascade optimization first."
        )
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_bert_artifact(
    models_root: Path, short_name: str, seed: int
) -> tuple[BERTClassifier, float]:
    from src.models.deep import BERTClassifier

    bert_root = models_root / "bert"
    if not bert_root.exists():
        raise FileNotFoundError(f"Missing BERT directory: {bert_root}")

    matched_dirs = []
    for run_dir in sorted(p for p in bert_root.iterdir() if p.is_dir()):
        sp = run_dir / "settings.json"
        if not sp.exists():
            continue
        with open(sp, "r", encoding="utf-8") as f:
            settings = json.load(f)
        if _matches_run(settings, short_name, seed):
            matched_dirs.append((run_dir, settings))

    if not matched_dirs:
        raise FileNotFoundError(
            f"No saved BERT model found in {bert_root} for {short_name}, seed={seed}"
        )

    run_dir, settings = matched_dirs[-1]
    model = BERTClassifier(
        model_name=str(run_dir),
        max_len=int(settings.get("max_len", 512)),
        name="bert",
        settings=settings,
    )
    disk_mb = _dir_or_files_size_mb([run_dir])
    return model, disk_mb


def load_custom_artifacts(
    models_root: Path, short_name: str, seed: int
) -> dict[tuple[str, str], dict]:
    import joblib
    from src.models.base_model import BaseModel

    custom_dir = models_root / "custom"
    if not custom_dir.exists():
        raise FileNotFoundError(f"Missing custom directory: {custom_dir}")

    allowed = {(m, f) for m, f, _ in CUSTOM_FAMILIES}
    artifacts: dict[tuple[str, str], dict] = {}

    for model_path in sorted(custom_dir.glob("*.joblib")):
        if model_path.name.endswith("_pipeline.joblib"):
            continue
        with open(model_path.with_suffix(".json"), "r", encoding="utf-8") as f:
            settings = json.load(f)
        if not _matches_run(settings, short_name, seed):
            continue

        model_key = model_path.stem.rsplit("_", 1)[0]
        feat_key = settings.get("features", settings.get("variant"))
        tok_type = settings.get("token_type")
        z_raw = settings.get("Z-pruning", settings.get("Z-prunning"))

        if (
            (model_key, feat_key) not in allowed
            or tok_type != FROZEN_TOKEN_TYPE
            or z_raw is None
            or float(z_raw) != FROZEN_Z
        ):
            continue

        pipe_path = custom_dir / f"{model_path.stem}_pipeline.joblib"
        artifacts[(model_key, feat_key)] = {
            "clf": BaseModel.load(model_path),
            "pipe": joblib.load(pipe_path),
            "disk_mb": _dir_or_files_size_mb(
                [model_path, pipe_path, model_path.with_suffix(".json")]
            ),
        }

    return artifacts


# =============================================================================
# End-to-end single-pass executors
# =============================================================================


def run_standalone_bert_once(
    raw_texts: list[str],
    bert_model: BERTClassifier,
    bert_batch_size: int,
) -> tuple[np.ndarray, dict]:
    from src.utils.preprocessing import get_text_clean

    with ResourceMonitor() as mon:
        t0 = time.perf_counter()
        clean_texts = [get_text_clean(t) for t in raw_texts]
        t1 = time.perf_counter()

        probs = bert_model.predict_proba(clean_texts, batch_size=bert_batch_size)
        _sync_cuda()
        t2 = time.perf_counter()

    metrics = {
        "wall_s": mon.wall_s,
        "cpu_s": mon.cpu_s,
        "t_classical_prep_vec_s": 0.0,
        "t_classical_clf_s": 0.0,
        "t_bert_prep_s": t1 - t0,
        "t_bert_infer_s": t2 - t1,
        "peak_rss_mb": mon.peak_rss_mb,
        "peak_pss_mb": mon.peak_pss_mb,
        "delta_rss_mb": max(0.0, mon.peak_rss_mb - mon.start_rss_mb),
        "peak_vram_alloc_mb": mon.peak_vram_alloc_mb,
        "peak_vram_reserved_mb": mon.peak_vram_reserved_mb,
        "cpu_energy_wh": mon.cpu_energy_wh,
        "gpu_energy_wh": mon.gpu_energy_wh,
        "total_energy_wh": mon.total_energy_wh,
        "delegated_ratio": 1.0,
    }
    return probs, metrics


def run_cascade_once(
    raw_texts: list[str],
    clf: BaseModel,
    vectorizer,
    tfidf,
    bert_model: BERTClassifier,
    certainty_threshold: float,
    bert_batch_size: int,
    pool: ProcessPoolExecutor | None,
    n_workers: int,
) -> tuple[np.ndarray, dict, np.ndarray]:
    import numpy as np
    from scipy.sparse import vstack as sparse_vstack
    from src.features.vectorizer import apply_vectorizer
    from src.utils.classical_worker import worker_prep_and_vec
    from src.utils.preprocessing import get_text_clean, tokenize_lower_batch

    with ResourceMonitor() as mon:
        # 1. Uncached tokenization + pruned CountVectorizer (+ optional TF-IDF)
        t0 = time.perf_counter()
        if pool is not None:
            chunks = _split_chunks(raw_texts, n_workers * 16)
            X_parts = list(pool.map(worker_prep_and_vec, chunks))
            X_test = sparse_vstack(X_parts, format="csr")
        else:
            tokens = tokenize_lower_batch(raw_texts)
            X_test = apply_vectorizer(tokens, vectorizer)

        if tfidf is not None:
            X_test = tfidf.transform(X_test)
        t1 = time.perf_counter()

        # 2. Classical inference + certainty routing
        base_probs = clf.predict_proba(X_test)
        certainty = np.maximum(base_probs, 1.0 - base_probs)
        if certainty_threshold >= 1.0:
            certain_mask = np.zeros_like(certainty, dtype=bool)
        else:
            certain_mask = certainty >= certainty_threshold
        delegated_idx = np.flatnonzero(~certain_mask)
        t2 = time.perf_counter()

        # 3. Text cleaning only for delegated documents
        delegated_texts = [get_text_clean(raw_texts[i]) for i in delegated_idx]
        t3 = time.perf_counter()

        # 4. DistilBERT inference only on delegated documents
        casc_probs = base_probs.copy()
        if delegated_texts:
            bert_probs = bert_model.predict_proba(
                delegated_texts, batch_size=bert_batch_size
            )
            _sync_cuda()
            casc_probs[delegated_idx] = bert_probs
        t4 = time.perf_counter()

    metrics = {
        "wall_s": mon.wall_s,
        "cpu_s": mon.cpu_s,
        "t_classical_prep_vec_s": t1 - t0,
        "t_classical_clf_s": t2 - t1,
        "t_bert_prep_s": t3 - t2,
        "t_bert_infer_s": t4 - t3,
        "peak_rss_mb": mon.peak_rss_mb,
        "peak_pss_mb": mon.peak_pss_mb,
        "delta_rss_mb": max(0.0, mon.peak_rss_mb - mon.start_rss_mb),
        "peak_vram_alloc_mb": mon.peak_vram_alloc_mb,
        "peak_vram_reserved_mb": mon.peak_vram_reserved_mb,
        "cpu_energy_wh": mon.cpu_energy_wh,
        "gpu_energy_wh": mon.gpu_energy_wh,
        "total_energy_wh": mon.total_energy_wh,
        "delegated_ratio": float(len(delegated_idx) / len(raw_texts)),
    }
    return casc_probs, metrics, delegated_idx


def _count_bert_tokens(bert_model: BERTClassifier, texts: list[str]) -> int:
    if not texts:
        return 0
    input_ids, _ = bert_model._encode(texts)
    return int(sum(len(seq) for seq in input_ids))


def benchmark_system(
    label: str,
    run_fn,
    n_warmup: int,
    n_runs: int,
) -> tuple[list[dict], np.ndarray, np.ndarray | None]:
    import torch
    from tqdm.auto import tqdm

    last_probs = None
    last_delegated_idx = None

    for _ in range(n_warmup):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        out = run_fn()
        last_probs = out[0]
        last_delegated_idx = out[2] if len(out) > 2 else None

    records: list[dict] = []
    for _ in tqdm(range(n_runs), desc=f"Benchmark {label}", ncols=95, leave=False):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        out = run_fn()
        last_probs = out[0]
        records.append(out[1])
        last_delegated_idx = out[2] if len(out) > 2 else None

    return records, last_probs, last_delegated_idx


# =============================================================================
# Main
# =============================================================================


def main(
    short_name: str,
    seed: int,
    cascade_mode: str = "one_se",
    n_warmup: int = 2,
    n_runs: int = 10,
    bert_batch_size: int = 32,
    n_workers: int | None = None,
) -> None:
    import numpy as np
    import pandas as pd
    from src.features.vectorizer import apply_vectorizer
    from src.utils.classical_worker import worker_init
    from src.utils.energy_monitor import get_nvml, get_rapl
    from src.utils.paths import RESULTS_DIR
    from src.utils.preprocessing import (
        _ensure_nltk_resources,
        get_text_clean,
        tokenize_lower_batch,
    )
    from src.utils.splits import load_test_fold

    if _get_psutil() is None:
        print(
            "[WARN] `psutil` not installed — RAM (RSS/PSS) and child CPU time metrics "
            "will be incomplete. Install with `pip install psutil`."
        )

    # Pre-initialize hardware energy sensors outside timed runs
    _, nvml_handle = get_nvml()
    rapl_reader = get_rapl()
    nvml_ok = nvml_handle is not None
    rapl_ok = rapl_reader.available
    print(
        f"[Energy Sensors] GPU NVML: {'OK' if nvml_ok else 'UNAVAILABLE'} | "
        f"CPU RAPL (Windows EMI): {'OK' if rapl_ok else 'UNAVAILABLE'}"
    )
    if not nvml_ok:
        print("[WARN] Install `nvidia-ml-py` for hardware GPU energy (Wh) profiling.")

    workers = _default_workers() if n_workers is None else max(1, n_workers)
    mp_method = "forkserver"

    dataset, folds = load_test_fold(short_name=short_name)
    test_idx = folds[0][1]
    raw_texts = [dataset["text"][i] for i in test_idx]
    y_test = np.asarray(dataset["label"], dtype=np.int32)[test_idx]
    n_docs = len(raw_texts)

    models_root = RESULTS_DIR / short_name / "test" / "models"
    cascade_cfg = load_cascade_config_yaml(short_name)
    yaml_key = MODE_TO_YAML_KEY[cascade_mode]

    bert_model, bert_disk_mb = load_bert_artifact(models_root, short_name, seed)
    custom_artifacts = load_custom_artifacts(models_root, short_name, seed)

    # Pre-count total BERT tokens on full test set (outside timed loop)
    clean_all = [get_text_clean(t) for t in raw_texts]
    total_bert_tokens = _count_bert_tokens(bert_model, clean_all)
    del clean_all

    # 1. Standalone DistilBERT benchmark (before starting forkserver / worker pool)
    bert_records, bert_probs, _ = benchmark_system(
        label="DistilBERT",
        run_fn=lambda: run_standalone_bert_once(
            raw_texts, bert_model, bert_batch_size
        ),
        n_warmup=n_warmup,
        n_runs=n_runs,
    )
    bert_wall_stats = summarize_samples([r["wall_s"] for r in bert_records])
    bert_cpu_stats = summarize_samples([r["cpu_s"] for r in bert_records])
    bert_cpu_wh_stats = summarize_samples([r["cpu_energy_wh"] for r in bert_records])
    bert_gpu_wh_stats = summarize_samples([r["gpu_energy_wh"] for r in bert_records])
    bert_tot_wh_stats = summarize_samples([r["total_energy_wh"] for r in bert_records])
    bert_trim_wall = bert_wall_stats["trimmed_mean"]
    bert_trim_total_wh = bert_tot_wh_stats["trimmed_mean"]

    raw_payload: dict[str, dict] = {
        "DistilBERT": {
            "disk_mb": round(bert_disk_mb, 2),
            "bert_tokens": total_bert_tokens,
            "wall_stats": bert_wall_stats,
            "cpu_stats": bert_cpu_stats,
            "cpu_energy_wh_stats": bert_cpu_wh_stats,
            "gpu_energy_wh_stats": bert_gpu_wh_stats,
            "total_energy_wh_stats": bert_tot_wh_stats,
            "runs": bert_records,
        }
    }

    def _make_row(
        system_name: str,
        records: list[dict],
        probs: np.ndarray,
        disk_mb: float,
        bert_tokens: int,
        cutoff: float | None,
    ) -> dict:
        wall = summarize_samples([r["wall_s"] for r in records])
        cpu = summarize_samples([r["cpu_s"] for r in records])
        c_pv = summarize_samples([r["t_classical_prep_vec_s"] for r in records])["trimmed_mean"]
        c_clf = summarize_samples([r["t_classical_clf_s"] for r in records])["trimmed_mean"]
        b_all = summarize_samples(
            [r["t_bert_prep_s"] + r["t_bert_infer_s"] for r in records]
        )["trimmed_mean"]

        cpu_wh = summarize_samples([r["cpu_energy_wh"] for r in records])["trimmed_mean"]
        gpu_wh = summarize_samples([r["gpu_energy_wh"] for r in records])["trimmed_mean"]
        tot_wh = summarize_samples([r["total_energy_wh"] for r in records])["trimmed_mean"]
        energy_saved_pct = (
            (1.0 - tot_wh / bert_trim_total_wh) * 100.0
            if bert_trim_total_wh > 0.0
            else 0.0
        )

        delegated_pct = records[0]["delegated_ratio"] * 100.0
        tokens_saved_pct = (1.0 - bert_tokens / total_bert_tokens) * 100.0
        acc_pct = float(np.mean((probs > 0.5).astype(int) == y_test) * 100.0)
        speedup = bert_trim_wall / wall["trimmed_mean"]
        throughput = n_docs / wall["trimmed_mean"]
        latency_ms = (wall["trimmed_mean"] / n_docs) * 1000.0

        return {
            "System": system_name,
            "Cutoff (%)": "—" if cutoff is None else f"{cutoff * 100:.2f}",
            "Test Acc (%)": f"{acc_pct:.2f}",
            "Delegated (%)": f"{delegated_pct:.2f}",
            "BERT Tokens Saved (%)": f"{tokens_saved_pct:.2f}",
            "Wall TrimMean (s)": f"{wall['trimmed_mean']:.3f}",
            "Wall Mean ± SD (s)": f"{wall['mean']:.3f} ± {wall['std']:.3f}",
            "Wall Median [IQR] (s)": f"{wall['median']:.3f} [{wall['iqr']:.3f}]",
            "Speedup (x)": f"{speedup:.2f}x",
            "Latency (ms/doc)": f"{latency_ms:.3f}",
            "Throughput (doc/s)": f"{throughput:.1f}",
            "Classical Prep+Vec+Clf (s)": f"{(c_pv + c_clf):.3f}",
            "BERT Stage (s)": f"{b_all:.3f}",
            "CPU Time TrimMean (s)": f"{cpu['trimmed_mean']:.3f}",
            "Peak RSS (MB)": f"{max(r['peak_rss_mb'] for r in records):.1f}",
            "Peak PSS (MB)": f"{max(r['peak_pss_mb'] for r in records):.1f}",
            "Peak VRAM (MB)": f"{max(r['peak_vram_alloc_mb'] for r in records):.1f}",
            "CPU Energy (Wh)": f"{cpu_wh:.4f}",
            "GPU Energy (Wh)": f"{gpu_wh:.4f}",
            "Total Energy (Wh)": f"{tot_wh:.4f}",
            "Energy Saved (%)": f"{energy_saved_pct:.2f}",
            "Disk Footprint (MB)": f"{disk_mb:.1f}",
        }

    rows = [
        _make_row(
            system_name="DistilBERT (Standalone)",
            records=bert_records,
            probs=bert_probs,
            disk_mb=bert_disk_mb,
            bert_tokens=total_bert_tokens,
            cutoff=None,
        )
    ]

    # 2. Cascade benchmarks for all 4 families
    # forkserver spawns a clean template interpreter (no torch/transformers)
    # and preloads classical_worker so workers share read-only pages via CoW.
    _ensure_nltk_resources()
    mp_ctx = mp.get_context(mp_method)
    mp_ctx.set_forkserver_preload(["src.utils.classical_worker"])

    sample_toks = tokenize_lower_batch(raw_texts[: min(10, n_docs)])

    for model_key, feat_key, fam_label in CUSTOM_FAMILIES:
        if (model_key, feat_key) not in custom_artifacts:
            raise KeyError(
                f"Missing saved Z={FROZEN_Z:g} artifact for ({model_key}, {feat_key})."
            )
        feat_cfg = (cascade_cfg.get(model_key) or {}).get(feat_key)
        if not feat_cfg or yaml_key not in feat_cfg:
            raise KeyError(
                f"Missing '{yaml_key}' for ({model_key}, {feat_key}) "
                f"in configs/{short_name}/cascade.yaml."
            )

        c_thr = float(feat_cfg[yaml_key])
        art = custom_artifacts[(model_key, feat_key)]
        orig_vec = art["pipe"]["vectorizer"]
        orig_z_keep = art["pipe"]["z_keep_indices"]

        pruned_vec = prune_vectorizer(orig_vec, orig_z_keep)
        X_orig = apply_vectorizer(sample_toks, orig_vec)[:, orig_z_keep]
        X_pruned = apply_vectorizer(sample_toks, pruned_vec)
        if X_orig.shape != X_pruned.shape or (X_orig - X_pruned).nnz != 0:
            raise RuntimeError(
                f"Pruned vectorizer mismatch for {fam_label}: "
                f"orig={X_orig.shape}, pruned={X_pruned.shape}"
            )

        orig_n = len(orig_vec.vocabulary_)
        new_n = len(pruned_vec.vocabulary_)
        dropped_pct = (1.0 - new_n / orig_n) * 100.0
        print(
            f"[Vocab Pruned] {fam_label}: {orig_n:,} -> {new_n:,} "
            f"({dropped_pct:.1f}% dropped)"
        )

        if workers > 1:
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=mp_ctx,
                initializer=worker_init,
                initargs=(pruned_vec,),
            ) as pool:
                records, casc_probs, delegated_idx = benchmark_system(
                    label=f"Cascade ({fam_label})",
                    run_fn=lambda a=art, v=pruned_vec, thr=c_thr, p=pool: run_cascade_once(
                        raw_texts=raw_texts,
                        clf=a["clf"],
                        vectorizer=v,
                        tfidf=a["pipe"]["tfidf"],
                        bert_model=bert_model,
                        certainty_threshold=thr,
                        bert_batch_size=bert_batch_size,
                        pool=p,
                        n_workers=workers,
                    ),
                    n_warmup=n_warmup,
                    n_runs=n_runs,
                )
        else:
            records, casc_probs, delegated_idx = benchmark_system(
                label=f"Cascade ({fam_label})",
                run_fn=lambda a=art, v=pruned_vec, thr=c_thr: run_cascade_once(
                    raw_texts=raw_texts,
                    clf=a["clf"],
                    vectorizer=v,
                    tfidf=a["pipe"]["tfidf"],
                    bert_model=bert_model,
                    certainty_threshold=thr,
                    bert_batch_size=bert_batch_size,
                    pool=None,
                    n_workers=1,
                ),
                n_warmup=n_warmup,
                n_runs=n_runs,
            )

        del_texts = [get_text_clean(raw_texts[i]) for i in delegated_idx]
        casc_bert_tokens = _count_bert_tokens(bert_model, del_texts)
        total_disk_mb = bert_disk_mb + art["disk_mb"]

        raw_payload[f"Cascade ({fam_label})"] = {
            "certainty_threshold": c_thr,
            "vocab_size_orig": orig_n,
            "vocab_size_pruned": new_n,
            "vocab_dropped_pct": round(dropped_pct, 2),
            "disk_mb_classical": round(art["disk_mb"], 2),
            "disk_mb_total": round(total_disk_mb, 2),
            "bert_tokens": casc_bert_tokens,
            "wall_stats": summarize_samples([r["wall_s"] for r in records]),
            "cpu_stats": summarize_samples([r["cpu_s"] for r in records]),
            "cpu_energy_wh_stats": summarize_samples([r["cpu_energy_wh"] for r in records]),
            "gpu_energy_wh_stats": summarize_samples([r["gpu_energy_wh"] for r in records]),
            "total_energy_wh_stats": summarize_samples([r["total_energy_wh"] for r in records]),
            "runs": records,
        }

        rows.append(
            _make_row(
                system_name=f"Cascade ({fam_label})",
                records=records,
                probs=casc_probs,
                disk_mb=total_disk_mb,
                bert_tokens=casc_bert_tokens,
                cutoff=c_thr,
            )
        )

    df = pd.DataFrame(rows)
    out_dir = RESULTS_DIR / "tables" / "benchmark" / short_name
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"{short_name}_seed{seed}_{cascade_mode}"

    df.to_csv(out_dir / f"efficiency_benchmark_{suffix}.csv", index=False)

    hw = get_hardware_metadata(
        bert_batch_size, workers, mp_method, nvml_ok, rapl_ok
    )
    with open(out_dir / f"efficiency_raw_{suffix}.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "dataset": short_name,
                "seed": seed,
                "cascade_mode": cascade_mode,
                "n_test_docs": n_docs,
                "n_warmup": n_warmup,
                "n_runs": n_runs,
                "hardware": hw,
                "systems": raw_payload,
            },
            f,
            indent=2,
        )

    md_text = (
        f"# Efficiency & Resource Benchmark on TEST ({short_name.upper()}, "
        f"seed={seed}, mode={cascade_mode})\n\n"
        f"- Test documents: {n_docs} | Warm-up runs: {n_warmup} | "
        f"Timed runs: {n_runs} (10% trimmed mean drops fastest & slowest run)\n"
        f"- Hardware: GPU={hw['gpu_name']} | CPU={hw['processor']} | "
        f"RAM={hw['ram_total_gb']} GB | BERT batch_size={bert_batch_size} | "
        f"Classical workers={workers} ({mp_method})\n"
        f"- Energy sensors: GPU={hw['gpu_energy_sensor']} | "
        f"CPU={hw['cpu_energy_sensor']}\n\n"
        + df.to_markdown(index=False)
        + "\n"
    )
    with open(out_dir / f"efficiency_benchmark_{suffix}.md", "w", encoding="utf-8") as f:
        f.write(md_text)

    print(f"\n{'=' * 110}")
    print(f"EFFICIENCY BENCHMARK ({short_name.upper()}, seed={seed}, mode={cascade_mode})")
    print(f"{'=' * 110}")
    print(df.to_string(index=False))
    print(f"\nSaved benchmark artifacts to: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--short_name", type=str, required=True, choices=["imdb", "rt", "yelp"]
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument(
        "--cascade_mode",
        type=str,
        default="one_se",
        choices=["one_se", "max_acc"],
    )
    parser.add_argument("--n_warmup", type=int, default=2)
    parser.add_argument("--n_runs", type=int, default=10)
    parser.add_argument("--bert_batch_size", type=int, default=32)
    parser.add_argument(
        "--n_workers",
        type=int,
        default=None,
        help="CPU workers for classical tokenization+vectorization (default: physical cores).",
    )
    args = parser.parse_args()

    main(
        short_name=args.short_name,
        seed=args.seed,
        cascade_mode=args.cascade_mode,
        n_warmup=args.n_warmup,
        n_runs=args.n_runs,
        bert_batch_size=args.bert_batch_size,
        n_workers=args.n_workers,
    )