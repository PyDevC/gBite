import time

import torch
from transformers import AutoModel, AutoTokenizer

from .bench_utils import bench_model
from .bench_config import ResultConfig

# Measure the performance per compiled shape
# Measure the trends according to recompilation
# Run in normal mode where you compile according to arbitrary shape

hf_models = {
    "hf_bert": "bert-base-uncased",
    "hf_distilbert": "distilbert-base-uncased",
    "hf_roberta": "roberta-base",
    "hf_albert": "albert-base-v2",
}

compilation_modes = {
    "eager": ["default"],
    "inductor": ["default", "reduce-overhead", "max-autotune"],
    "gbite": ["default"],
}

DEFAULT_INPUT = "The capital of France is Paris."
BENCH_INPUT = "The capital of Germany is Berlin."

class BenchmarkHfModel:
    """Benchmark model based on the given configuration. Run benchmark or profile
    model for various metrics: latency, throughput, peak mem usage, etc.
    """
    def __init__(self, model_name, backend, dynamic, batch_sizes, num_warmup, num_iter):
        self.model_name = model_name
        self.model = None
        self.tokenizer = None
        self.backend = backend
        self.dynamic = dynamic
        self.batch_sizes = batch_sizes
        self.num_warmup = num_warmup
        self.num_iter = num_iter

    def _load_model_and_tokenizer(self):
        self.tokenizer = AutoTokenizer.from_pretrained(hf_models[self.model_name])
        self.model = AutoModel.from_pretrained(hf_models[self.model_name]).eval()
        self.model = self.model.cuda()

    def compile_model(self, model, inputs):
        """Trigger and time compilation for a single shape.

        torch.compile is lazy: the first forward pass performs the actual
        compilation, so a single call is enough to trigger (and time) it.
        """
        try:
            from .bench_utils import _is_out_of_memory_error, _clear_memory

            start = time.time()
            with torch.no_grad():
                model(inputs)
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            compile_time = (time.time() - start) * 1000
            return compile_time
        except Exception as e:
            from .bench_utils import _is_out_of_memory_error, _clear_memory

            if _is_out_of_memory_error(e):
                _clear_memory()
                raise
            raise

    def run_model(self, model, inputs, batch_sizes, seqlens, profile):
        # inputs are [[[...], [...]], [[...], [...]], [[...], [...]]]
        # only ... will be passed as input in the model
        records = []
        for batch_size, batched_inputs in zip(batch_sizes, inputs):
            for seqlen, batched_input in zip(seqlens, batched_inputs):
                try:
                    result_record = bench_model(model, batched_input, profile=profile)
                except Exception as e:
                    from .bench_utils import _is_out_of_memory_error, _clear_memory

                    if _is_out_of_memory_error(e):
                        _clear_memory()
                        result_record = {
                            "device_name": None,
                            "power": 0,
                            "memory_used": 0,
                            "memory_total": 0,
                            "gpu_utilization": 0,
                            "latency_p20": 0,
                            "latency_p50": 0,
                            "latency_p80": 0,
                            "peak_model_memory": 0,
                            "kernel_time": 0,
                            "kernel_count": 0,
                            "distinct_kernels": 0,
                            "profiling": None,
                            "status": "oom",
                            "error_type": "OutOfMemoryError",
                            "error": str(e),
                        }
                    else:
                        raise
                result_record.update({
                    "batch_size": batch_size,
                    "seqlen": seqlen,
                })
                records.append(result_record)

        return records

    def compile_for_one_shape(self, mode, compile_inputs, bench_inputs, batch_sizes, seqlens, profile):
        """Compile for one shape, benchmark it, then repeat for the next shape.

        Every shape gets its own freshly compiled model so compile_time
        reflects the cold compilation cost of that single shape.
        """
        records = []
        for batch_size, compile_batch, bench_batch in zip(batch_sizes, compile_inputs, bench_inputs):
            for seqlen, compile_input, bench_input in zip(seqlens, compile_batch, bench_batch):
                torch._dynamo.reset()
                compiled_model = torch.compile(
                    self.model, backend=self.backend, dynamic=self.dynamic, mode=mode
                )
                print("start compilation")
                try:
                    compile_time = self.compile_model(compiled_model, compile_input)
                except Exception as e:
                    from .bench_utils import _is_out_of_memory_error, _clear_memory

                    if _is_out_of_memory_error(e):
                        _clear_memory()
                        record = {
                            "device_name": None,
                            "power": 0,
                            "memory_used": 0,
                            "memory_total": 0,
                            "gpu_utilization": 0,
                            "latency_p20": 0,
                            "latency_p50": 0,
                            "latency_p80": 0,
                            "peak_model_memory": 0,
                            "kernel_time": 0,
                            "kernel_count": 0,
                            "distinct_kernels": 0,
                            "profiling": None,
                            "status": "oom",
                            "error_type": "OutOfMemoryError",
                            "error": str(e),
                        }
                        record.update({
                            "batch_size": batch_size,
                            "seqlen": seqlen,
                            "compile_time": 0,
                        })
                        records.append(record)
                        continue
                    else:
                        raise
                print("done compilation")
                try:
                    record = bench_model(compiled_model, bench_input, profile=profile)
                except Exception as e:
                    from .bench_utils import _is_out_of_memory_error, _clear_memory

                    if _is_out_of_memory_error(e):
                        _clear_memory()
                        record = {
                            "device_name": None,
                            "power": 0,
                            "memory_used": 0,
                            "memory_total": 0,
                            "gpu_utilization": 0,
                            "latency_p20": 0,
                            "latency_p50": 0,
                            "latency_p80": 0,
                            "peak_model_memory": 0,
                            "kernel_time": 0,
                            "kernel_count": 0,
                            "distinct_kernels": 0,
                            "profiling": None,
                            "status": "oom",
                            "error_type": "OutOfMemoryError",
                            "error": str(e),
                        }
                    else:
                        raise
                record.update({
                    "batch_size": batch_size,
                    "seqlen": seqlen,
                    "compile_time": compile_time,
                })
                records.append(record)

        return records

    def compile_for_n_shapes(self, mode, compile_inputs, bench_inputs, batch_sizes, seqlens, profile):
        """Compile a single model for every shape, then benchmark all of them.

        Compilation is triggered on every (batch_size, seqlen) pair up front,
        so the whole benchmark runs on an already compiled model.
        """
        compiled_model = torch.compile(
            self.model, backend=self.backend, dynamic=self.dynamic, mode=mode
        )
        compile_time = self._compile_for_shapes(compiled_model, compile_inputs)
        records = self.run_model(compiled_model, bench_inputs, batch_sizes, seqlens, profile)
        for record in records:
            record["compile_time"] = compile_time

        return records

    def _compile_for_shapes(self, model, compile_inputs):
        """Trigger compilation for every shape and time the whole batch."""
        from .bench_utils import _is_out_of_memory_error, _clear_memory

        start = time.time()
        with torch.no_grad():
            for batched_inputs in compile_inputs:
                for batched_input in batched_inputs:
                    try:
                        model(batched_input)
                    except Exception as e:
                        if _is_out_of_memory_error(e):
                            _clear_memory()
                            raise
                        raise
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        return (time.time() - start) * 1000

    def _build_batched_input(self, batch_size, seqlen, text):
        """Tokenize text into exactly seqlen tokens without padding.

        The text is repeated so that truncation alone reaches the requested
        length; since every row is identical the batch needs no padding.
        """
        seqlen = min(seqlen, self.model.config.max_position_embeddings)
        tokens = self.tokenizer.encode(text, add_special_tokens=False, return_tensors="pt")[0]
        repeat_count = (seqlen // tokens.numel()) + 1
        single_seq = tokens.repeat(repeat_count)[:seqlen]
        batched_ids = single_seq.unsqueeze(0).repeat(batch_size, 1).cuda()
        return batched_ids

    def _build_inputs(self, batch_sizes, seqlens):
        compile_inputs = [] # batch_size = [range]
        bench_inputs = [] # batch_size = [range]
        for batch_size in batch_sizes:
            compile_batch = [] # seqlen = [range]
            bench_batch = [] # seqlen = [range]
            for seqlen in seqlens:
                compile_batch.append(
                    self._build_batched_input(batch_size, seqlen, DEFAULT_INPUT)
                )
                bench_batch.append(
                    self._build_batched_input(batch_size, seqlen, BENCH_INPUT)
                )
            compile_inputs.append(compile_batch)
            bench_inputs.append(bench_batch)

        return compile_inputs, bench_inputs

    def benchmark(self, seqlens, result_config, profile=False, compile_strategy="one_shape"):
        return self.benchmark_range(seqlens, result_config, profile, compile_strategy)

    def benchmark_range(
        self, seqlens, result_config: ResultConfig, profile=False, compile_strategy="one_shape"
    ):
        modes = compilation_modes[self.backend]
        self._load_model_and_tokenizer()
        result_config.init_records(
            len(modes) * len(self.batch_sizes) * len(seqlens)
        )
        with torch.no_grad(), torch.autocast("cuda"):
            for mode in modes:
                compile_inputs, bench_inputs = self._build_inputs(self.batch_sizes, seqlens)
                if self.backend == "eager":
                    records = self.run_model(
                        self.model, bench_inputs, self.batch_sizes, seqlens, profile
                    )
                elif compile_strategy == "n_shapes":
                    records = self.compile_for_n_shapes(
                        mode, compile_inputs, bench_inputs, self.batch_sizes, seqlens, profile
                    )
                else:
                    records = self.compile_for_one_shape(
                        mode, compile_inputs, bench_inputs, self.batch_sizes, seqlens, profile
                    )

                for record in records:
                    result_config.add(record, mode)
