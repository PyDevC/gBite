import os
import pandas as pd
import numpy as np
import seaborn as sns

def compute_speedup(df, baseline="eager"):
    time_col = "latency_p50"
    if df.empty or time_col not in df:
        return df

    df = df.copy()
    keys = ["model", "device", "seqlen", "batch_size"]
    
    base = df.loc[df["backend"] == baseline, keys + [time_col]].copy()
    base["_base_time"] = pd.to_numeric(base[time_col], errors="coerce")
    base = base[keys + ["_base_time"]].drop_duplicates(subset=keys)
    
    merged = df.merge(base, on=keys, how="left")
    df["speedup_vs_eager"] = merged["_base_time"].to_numpy() / np.array((pd.to_numeric(df[time_col], errors="coerce")))
    return df

def enhance_dataframe(df):
    """Calculates continuous hardware workload metrics for unified plotting."""
    df = df.copy()
    if not df.empty and "batch_size" in df.columns and "seqlen" in df.columns:
        df["total_tokens"] = df["batch_size"] * df["seqlen"]
        mem_col = "peak_memory_mb" if "peak_memory_mb" in df.columns else "peak_model_memory"
        if mem_col in df.columns:
            df["memory_per_token_mb"] = pd.to_numeric(df[mem_col], errors="coerce") / df["total_tokens"]
    return df

def print_report(df):
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt

def _combos(sub):
    sub = sub.copy()
    if "mode" not in sub:
        sub["mode"] = "default"
    sub["mode"] = sub["mode"].fillna("default")
    return sub.groupby(["backend", "dynamic", "mode"])

def _label(backend, dynamic, mode):
    parts = [backend]
    if mode and str(mode) not in ("default", "nan"):
        parts.append(str(mode))
    parts.append("dynamic" if dynamic else "static")
    return " ".join(parts)


def plot_speedup_heatmaps(df, model, device, out_dir):
    """Generates a compressed 2D matrix layout of speedup factors per backend."""
    plt = _pyplot()

    df_speedup = compute_speedup(df)
    sub = df_speedup[(df_speedup["model"] == model) & (df_speedup["device"] == device)].copy()
    
    if "dynamic" in sub.columns:
        sub = sub[sub["dynamic"] == False]
    if "mode" in sub.columns:
        sub = sub[sub["mode"] == "default"]
    sub = sub.drop_duplicates(subset=["backend", "seqlen", "batch_size"])
    
    backends = [b for b in sub["backend"].unique() if b != "eager"]
    if not backends:
        return None

    fig, axes = plt.subplots(1, len(backends), figsize=(5.5 * len(backends), 4.5), squeeze=False)
    
    generated = False
    for idx, backend in enumerate(backends):
        ax = axes[0][idx]
        b_sub = sub[sub["backend"] == backend]
        if b_sub.empty:
            continue

        matrix = b_sub.pivot(index="seqlen", columns="batch_size", values="speedup_vs_eager")
        print(matrix)

        if matrix.empty:
            continue

        sns.heatmap(
            matrix,
            annot=True,
            fmt=".1f",
            cmap="coolwarm",
            center=1.0,
            ax=ax,
            cbar_kws={'label': 'Speedup Factor (vs Eager)'}
        )
        ax.set_title(f"{backend.upper()} Relative Speedup", fontsize=11, fontweight="bold")
        ax.set_xlabel("Batch Size")
        ax.set_ylabel("Sequence Length")
        generated = True
        
    fig.tight_layout()
    path = os.path.join(out_dir, f"1_speedup_heatmap_{model}_{device}.png")
    if generated:
        fig.savefig(path, dpi=300)
        plt.close(fig)
        return path
    plt.close(fig)
    return None

def plot_latency_memory_tradeoff(df, model, device, out_dir):
    """Plots 2D optimization paths across batch dimensions for key workloads."""
    plt = _pyplot()
    time_col = "time_consumed" if "time_consumed" in df.columns else "latency_p50"
    mem_col = "peak_memory_mb" if "peak_memory_mb" in df.columns else "peak_model_memory"
    sub = df[(df["model"] == model) & (df["device"] == device)]
    if sub.empty or time_col not in sub or mem_col not in sub:
        return None

    target_seqlens = [s for s in [32, 128, 512] if s in sub["seqlen"].unique()]
    if not target_seqlens:
        target_seqlens = sorted(sub["seqlen"].dropna().unique())[:3]

    fig, axes = plt.subplots(1, len(target_seqlens), figsize=(5.5 * len(target_seqlens), 4.5), squeeze=False)
    
    for idx, seqlen in enumerate(target_seqlens):
        ax = axes[0][idx]
        s_data = sub[sub["seqlen"] == seqlen]
        
        for (backend, dynamic, mode), g in _combos(s_data):
            g = g.sort_values("batch_size")
            label = _label(backend, dynamic, mode)
            
            ax.plot(g[time_col], g[mem_col], marker="o", markersize=4, label=label, alpha=0.8)
            
            batch_sizes = g["batch_size"].dropna()
            if not batch_sizes.empty:
                for bs in [batch_sizes.min(), batch_sizes.max()]:
                    pt = g[g["batch_size"] == bs]
                    if not pt.empty:
                        ax.text(
                            pt[time_col].values[0],
                            pt[mem_col].values[0],
                            f" B{bs}",
                            fontsize=7,
                            alpha=0.7,
                        )
                    
        ax.set_title(f"Pareto Frontier (SeqLen={seqlen})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Latency (ms)")
        ax.set_ylabel("Peak Memory (MB)")
        ax.grid(True, alpha=0.2, linestyle="--")
        try:
            ax.legend(fontsize=7, loc="best")
        except Exception:
            pass
        
    fig.tight_layout()
    path = os.path.join(out_dir, f"2_resource_pareto_frontier_{model}_{device}.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path

def plot_compile_overhead_amortization(df, model, device, out_dir):
    """Simulates cumulative execution cost over time to map framework payoff points."""
    plt = _pyplot()
    time_col = "time_consumed" if "time_consumed" in df.columns else "latency_p50"
    sub = df[(df["model"] == model) & (df["device"] == device)]
    if sub.empty or "compile_time" not in sub or time_col not in sub:
        return None

    sample = sub[(sub["batch_size"] == 32) & (sub["seqlen"] == 128)]
    if sample.empty:
        sample = sub.sort_values(["seqlen", "batch_size"]).iloc[[len(sub)//2]]
        
    actual_seq = sample["seqlen"].values[0] if not sample.empty else "N/A"
    actual_bs = sample["batch_size"].values[0] if not sample.empty else "N/A"

    import numpy as np
    query_steps = np.logspace(0, 5, num=100) # Simulate 1 to 100,000 queries

    fig, ax = plt.subplots(figsize=(6, 4.5))
    has_data = False

    for (backend, dynamic, mode), g in _combos(sample):
        if g.empty:
            continue
        latency = pd.to_numeric(g[time_col].values[0], errors="coerce")
        compile_ms = pd.to_numeric(g["compile_time"], errors="coerce").fillna(0).values[0] # type: ignore[fillna is Unknown]
        if pd.isna(latency): # type: ignore
            continue
        
        cumulative_time_sec = (compile_ms + (latency * query_steps)) / 1000.0 # type: ignore[type incompatibility]
        
        ax.plot(query_steps, cumulative_time_sec, label=_label(backend, dynamic, mode), linewidth=2)
        has_data = True

    if not has_data:
        plt.close(fig)
        return None

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title(f"Compilation Amortization (SeqLen={actual_seq}, BS={actual_bs})", fontsize=10, fontweight="bold")
    ax.set_xlabel("Number of Inferences Executed (Log Scale)")
    ax.set_ylabel("Total Service Runtime Cost (Seconds, Log Scale)")
    ax.grid(True, alpha=0.3, which="both", linestyle=":")
    ax.legend(fontsize=8)
    
    fig.tight_layout()
    path = os.path.join(out_dir, f"3_compile_amortization_{model}_{device}.png")
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return path


def generate_plots(df, out_dir=".cache/plots"):
    if df.empty:
        return []
    os.makedirs(out_dir, exist_ok=True)
    
    df = enhance_dataframe(df)
    
    paths = []
    for (model, device), _ in df.groupby(["model", "device"], dropna=False):
        for plot_fn in (
            plot_speedup_heatmaps,
            plot_latency_memory_tradeoff,
            plot_compile_overhead_amortization
        ):
            path = plot_fn(df, model, device, out_dir)
            print(path)
            if path is not None:
                paths.append(path)
                
    return paths
