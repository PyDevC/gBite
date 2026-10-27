from pathlib import Path

import numpy as np
import pandas as pd


class BenchRecord:
    """Fixed-size collector for the per-run metrics returned by ``bench_model``.
    Each field is a pre-allocated column; missing metrics (e.g. kernel stats
    when profiling is disabled) stay ``NaN`` instead of a misleading zero.
    """

    _metric_fields = [
        "power",
        "memory_used",
        "memory_total",
        "gpu_utilization",
        "latency_p20",
        "latency_p50",
        "latency_p80",
        "peak_model_memory",
        "kernel_count",
        "distinct_kernels",
        "kernel_time",
    ]

    _status_fields = [
        "status",
        "error_type",
        "error",
    ]

    def __init__(self, record_size):
        self.record_size = record_size
        self.record = {
            field: np.full((record_size,), np.nan, dtype=np.float32)
            for field in self._metric_fields
        }
        self.status = {
            field: [None] * record_size
            for field in self._status_fields
        }
        self.profiling_info = [None] * record_size
        self.idx = 0

    def append(self, record):
        if self.idx >= self.record_size:
            raise IndexError(
                "record has reached its predefined limit, cannot enter more values."
            )

        for field in self._metric_fields:
            value = record.get(field)
            if value is not None:
                try:
                    self.record[field][self.idx] = value
                except Exception:
                    pass
        for field in self._status_fields:
            value = record.get(field)
            if value is not None:
                self.status[field][self.idx] = str(value) if isinstance(value, Exception) is False else str(value)
        self.profiling_info[self.idx] = record.get("profiling")
        self.idx += 1

    @property
    def profiles(self):
        return [prof for prof in self.profiling_info if prof is not None]

    def to_dataframe(self):
        df = pd.DataFrame(self.record)
        for field in self._status_fields:
            df[field] = self.status[field]
        return df


class ResultConfig:
    """Collects ``bench_model`` records for one model/backend and writes CSVs.
    with all compilation modes gathered in a single file.
    """

    meta_columns = [
        "model", "backend", "mode", "dynamic", "compile_strategy", "device",
        "device_name", "seqlen", "batch_size", "compile_time",
    ]
    metric_columns = BenchRecord._metric_fields
    status_columns = BenchRecord._status_fields
    columns = meta_columns + metric_columns + status_columns

    def __init__(self, model, backend, dynamic, device, compile_strategy="one_shape", mode="default"):
        self.model: str = model
        self.backend: str = backend
        self.mode: str = mode
        self.dynamic: bool = dynamic
        self.compile_strategy: str = compile_strategy
        self.device: str = device
        self.bench_record: BenchRecord | None = None
        self.meta: list = []
        self.df: pd.DataFrame = pd.DataFrame(columns=self.columns)

    def init_records(self, record_size):
        """Allocate the underlying record buffer before benchmarking."""
        self.bench_record = BenchRecord(record_size)

    def add(self, record, mode):
        """Append a single ``bench_model`` result with its run metadata."""
        if self.bench_record is None:
            raise RuntimeError("call init_records before adding benchmark results")

        self.bench_record.append(record)
        self.meta.append({
            "model": self.model,
            "backend": self.backend,
            "mode": mode,
            "dynamic": self.dynamic,
            "compile_strategy": self.compile_strategy,
            "device": self.device,
            "device_name": record.get("device_name"),
            "seqlen": record.get("seqlen"),
            "batch_size": record.get("batch_size"),
            "compile_time": record.get("compile_time") if record.get("compile_time") is not None else 0,
        })

    def to_dataframe(self):
        if self.bench_record is None:
            return pd.DataFrame(columns=self.columns)

        meta_df = pd.DataFrame(self.meta)
        metric_df = self.bench_record.to_dataframe()
        self.df = pd.concat(
            [meta_df.reset_index(drop=True), metric_df.reset_index(drop=True)],
            axis=1,
        )
        return self.df[self.columns]

    def save(self, save_path, save=True):
        """Write the benchmark results to a CSV and return the dataframe."""
        df = self.to_dataframe()
        if not save or df.empty:
            return df

        dynamic = "with_dynamic" if self.dynamic else "without_dynamic"
        out_dir = Path(save_path) / self.backend / self.device
        out_dir.mkdir(parents=True, exist_ok=True)

        out_file = out_dir / f"result_{self.model}_{dynamic}_{self.compile_strategy}.csv"
        df.to_csv(out_file, index=False)

        return df
