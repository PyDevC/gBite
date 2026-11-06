# gBite Compiler Plan

**Status:** Living design document  
**Scope:** First-stage compiler pipeline (inference, NVIDIA CUDA, Triton backend)  
**Last consolidated:** 2026-11-04

This document records the design decisions agreed in discussion, the current state of the
repository, the intended compiler architecture, the milestone plan, and the workload division.
It is the reference for implementation progress.

---

## 0. Operating rules (non-negotiable)

These rules apply to every agent and every contributor working from this document.

1. **Never install anything.**
   - The agent must not install, upgrade, downgrade, or remove any software.
   - This includes Python packages, PyTorch, Triton, CUDA, nvcc, compilers, drivers, system
     packages, Rust crates, Node packages, and container images.
   - This includes `pip`, `pip3`, `python -m pip`, `uv`, `poetry`, `conda`, `mamba`, `apt`,
     `dnf`, `yum`, `pacman`, `brew`, `npm`, `yarn`, `cargo install`, `nix`, and any equivalent.
   - Do not run a command whose side effect is installation, even if the install is "just one
     package" or "already cached".

2. **Never test the model by installing a dependency.**
   - If a test, benchmark, import, or code path needs a missing dependency, **stop and ask the
     user** to install it and to run the command.
   - Do not work around a missing dependency by installing it, vendoring it, downloading it, or
     changing the environment.
   - Not even PyTorch may be installed by the agent.

3. **Ask the user to test and to install.**
   - All model execution, GPU tests, benchmarks, and dependency installation are user-run.
   - The agent may write code, inspect files, run static checks that cannot mutate the
     environment, and prepare exact commands for the user.
   - The agent must state clearly which commands were **not** run and why.
   - The agent must never claim a performance or correctness result it did not observe.

4. **No silent environment mutation.**
   - Do not modify shell profiles, environment variables, global caches, site-packages, or
     system configuration.
   - Do not download model weights, checkpoints, or datasets without explicit user approval.

5. **Report honestly.**
   - If something is untested, say "not run".
   - If a result is from an older command, mark it as stale.
   - If a test fails for an environment reason, report it instead of installing a fix.

6. **Use the user's environment.**
   - The user owns the Python environment, CUDA toolkit, driver, and Triton installation.
   - The agent may read versions (`python --version`, `pip show` is read-only) but must not
     change them.
   - Any command that could trigger a download or compile-and-install cycle must be proposed to
     the user first.

7. **Never commit `PLAN.md`.**
   - `PLAN.md` is a local working document.
   - It may be edited freely, but it must remain untracked and must never appear in a commit,
     tag, or release artifact.
   - Do not `git add PLAN.md`, do not amend a commit to include it, and do not stage it indirectly
     with `git add -A` / `git add .`.

---

## 1. Current state of gBite

This is the honest baseline. It is a skeleton, not yet a compiler.

| Area | Current state | Status |
|---|---|---|
| Package | `gBite` installable via `pyproject.toml` | present |
| Dynamo backend | `bite_compile` registered as a `torch._dynamo` backend | present |
| AOTAutograd | `compile_trace` uses `aot_autograd(fw_compiler=fw_compile, ...)` | present |
| FX walking | `FxGraphLowering(torch.fx.Interpreter)` visits nodes | present |
| Tensor IR | Op tag classes (`PointwiseOp`, `ShapeOp`, `TensorReduceOp`, ...) | partial, no graph, no shape inference |
| Compute IR | `LinearOp`, `MatmulOp`, `SoftmaxOp`, `EmbeddingOp`, ... | partial, not connected to a pass |
| Loop IR | `ir/expr.py`, `ir/stmt.py`, `ir/func.py`, `ir/module.py` | stubs; nothing constructs or consumes them |
| Graph identity | No `Graph`/`Node`/value identity; flat `operations` list | missing |
| Shape inference | None; `TensorType` stores whatever the FX meta gave it | missing |
| Shape analysis | None | missing |
| Fusion | None | missing |
| Fission | None | missing |
| Block IR | None | missing |
| Triton IR / codegen | None; no Triton import in `gBite/` | missing |
| Runtime / wrapper | `bite_compile` returns the original `gm` | missing |
| Dynamic shapes | None | missing |
| Autotuning | None | missing |
| Correctness tests | One smoke test that runs BERT and asserts nothing | partial/ineffective |
| Benchmark harness | Measures `eager` and `inductor` only | present but does not test gBite |

### Immediate known defects in the current code

- `gBite/__init__.py`: `bite_compile` returns `gm`, so the "compiled" model runs eager FX.
- `gBite/frontend/dynamo.py`: `fw_compile` prints every op, then returns `gm`.
- `gBite/frontend/graph.py`: `call_function` appends ops to a flat list; no graph edges.
- `gBite/frontend/graph.py`: `placeholder` does not add a graph input; `get_attr` returns a real
  `nn.Parameter`; `call_method`/`call_module` are `pass`.
- `gBite/frontend/lowering.py`:
  - `where` drops the condition.
  - `softmax` and `dropout` are registered through a two-argument wrapper that passes the wrong
    value as the op parameter.
  - dropout is registered twice.
  - reductions read `tensor.dtype`, which `PointwiseOp` does not provide.
  - slice/embedding/repeat store incomplete op state.
- No op computes an output shape or dtype.
- No `forward`/reference execution for IR ops.
- The two IR hierarchies (Tensor/Compute vs Expr/Stmt) are disconnected.
- Unsupported ops fall back to eager values mixed with IR objects.
- The current smoke test imports `bert_pytorch`, which is not declared in `pyproject.toml`, and
  asserts nothing.

---

## 2. Thesis and direction

gBite is a **PyTorch compile backend** that lowers a model to **Triton** and targets **dynamic
shapes**. It is not a serving stack and it is not an eager graph rewriter.

The intended high-level pipeline:

```text
torch._dynamo
   ↓  FX graph
aot_autograd (inference first)
   ↓
Tensor IR + Compute IR          # semantic, SSA, shape/dtype-aware
   ↓  decomposition
Tensor IR primitives
   ↓  Loop formation
Loop IR per operation
   ↓  fusion + global loop optimization
Imperative Loop IR super-program (phases + barriers)
   ↓  fission (late, but before block scheduling)
Final Loop IR kernels + workspace buffers
   ↓  per-kernel scheduling
Block IR / Tile IR
   ↓  Triton-specific lowering
Triton Blocked IR
   ↓  autotune + hardware passes
Python Triton source + wrapper
```

Key strategic distinction from Emmy and from Inductor:

- **Inductor** is the direct performance baseline for a `torch.compile` backend.
- **Emmy** is a mature reference for layered IR, one-kernel-per-`LoopOp`, tile scheduling,
  evidence-driven search, and triangulated backends.
- **gBite's differentiator** is a Triton backend with an explicit global super-program view and
  an intentional path to shape-polymorphic code (compile once, avoid Dynamo recompiles within a
  shape class), rather than copying Emmy's whole evidence/runtime stack.
- **Strategic niche:** Emmy's `torch.compile(..., backend="emmy")` path currently requires
  `dynamic=False`; its dynamic-shape support lives in its own CLI/compiler path. If gBite makes
  `torch.compile(..., dynamic=True)` work with Triton and bucket dispatch, it targets a real gap.

---

## 3. Scope and non-goals

### In scope for the first stage

- Inference only (`torch.no_grad()`).
- NVIDIA CUDA targets through Triton.
- AOTAutograd frontend, static shapes first, symbolic shapes next.
- BERT-family transformer inference as the first end-to-end model.
- Elementwise, reduction, layout/index-map, matmul/linear, softmax, layer-norm, embedding, and
  the fused patterns needed by transformer blocks.
- An imperative Loop IR super-program with phases and barriers.
- Late fission into multiple kernels, with workspace materialization.
- Block IR scheduling for elementwise/reduction kernels first, then matmul.
- Triton Blocked IR, Triton codegen, and a Python wrapper.
- Autotuning and a persistent compile cache.
- Shape analysis and shape-class dispatch.
- A correctness and benchmark harness the user can run.

### Explicit non-goals for the first stage

- Training / autograd (the backward compiler is a later stage).
- CPU, ROCm, Metal, or distributed backends.
- Quantized checkpoints and mixed precision beyond basic fp16/bf16/fp32 support.
- Serving, HTTP, paged attention, KV-cache management, or vLLM integration.
- Full production guard elimination.
- A general evidence/prior system like Emmy's.
- Copying Emmy's `Fold` algebra or its full tile catalog.
- A literal whole-model single Triton launch.
- Guaranteed bit-exact numerics across fusion/fission.

---

## 4. Terminology

| Term | Meaning in gBite |
|---|---|
| **Tensor IR** | SSA dataflow graph of tensor primitives with known shape/dtype: elementwise, reduce, index-map, gather/scatter, matmul, etc. |
| **Compute IR** | Semantic high-level ops kept before decomposition (`Linear`, `Matmul`, `Softmax`, `LayerNorm`, `Embedding`). Each has `decompose()` and `schedule()` paths. |
| **Loop IR** | Imperative program with loop nests, phases, barriers, loads/stores, reductions, and workspaces. |
| **Super-program / super-kernel** | The single imperative Loop IR program that spans the model/region before fission. It is **not** a single launch. |
| **Phase** | A parallel region of the super-program. Work inside a phase is independent across its parallel iteration space. |
| **Barrier** | Grid-wide synchronization and memory fence. All writes before it are visible to all blocks after it. Becomes a kernel launch after fission. |
| **Fission** | Splitting the super-program at barriers and resource limits into final Loop IR kernels plus workspace buffers. |
| **Block IR / Tile IR** | Target-agnostic schedule per kernel: grid extents, tile shapes, warps, shared memory, staging, vectorization, layout, masks. |
| **Triton Blocked IR** | Backend-specific IR close to `tl.*`: `program_id`, `arange`, `load`, `store`, `dot`, reductions, masks, static ranges. |
| **ShapeEnv** | Symbolic shape environment: variables, equality/divisibility/bounds constraints, simplification, and proof queries. |
| **Shape class / bucket** | A set of runtime shapes satisfying the constraints a compiled program was built for. |
| **Wrapper** | The callable returned to PyTorch: binds constants, allocates outputs/workspaces, passes runtime shape args, selects the shape bucket, launches kernels. |
| **Reference executor** | A numpy/torch interpreter for Tensor IR or Loop IR used to prove fusion/fission correctness without Triton. |
| **Triangulation** | Comparing Tensor IR reference vs Loop IR reference vs Triton output to localize bugs. |

---

## 5. Architecture and stage contracts

This section is the implementation contract. A stage may change internally, but the invariants and
the interfaces at its boundaries are frozen until a deliberate revision of this document.

### 5.1 Global invariants

These hold at every stage and in every pass.

1. **IR values are typed and owned by a graph or program.**
   - Every value has an identity, a shape, a dtype, a device, and a producer.
   - An op never points at a raw eager tensor unless that tensor is an explicit constant node.
   - Never mix IR values and eager tensors in the same value position.

2. **One representation, many dialects.**
   - Tensor, Compute, Loop, Block, and Triton Blocked ops are dialects inside a shared container,
     not parallel universes.
   - A pass replaces ops or rewrites bodies in place; it does not translate between two unrelated
     class hierarchies.

3. **Shapes and dtypes are inferred, never copied from the frontend as truth.**
   - The frontend's FX metadata is a hint used for validation, not the source of truth.
   - Every op exposes `infer_output_shape` and `infer_output_dtype` (or a combined
     `infer_output_meta`).
   - Shape inference must be total: unsupported shape patterns fail loudly at compile time.

4. **Legality is separate from performance.**
   - Passes enumerate semantically legal alternatives.
   - Tile sizes, warp counts, fusion choices, and kernel counts are selected by heuristics,
     autotuning, or measured evidence — never hard-coded inside a semantic lowering pass.
   - In the first stage the "evidence" can be a deterministic heuristic table; the interface must
     still allow replacement.

5. **Late fission, earlier legality.**
   - Loop IR sees the whole region as one imperative super-program.
   - Fission happens at the end of Loop IR.
   - No per-kernel block tiling, warp mapping, shared-memory staging, or autotuning decision may be
     baked into Loop IR.

6. **Every stage is interpretable without the next one.**
   - Tensor IR has a reference executor.
   - Loop IR has a phase interpreter.
   - Triangulation (Tensor IR reference vs Loop IR reference vs Triton) localizes bugs.

7. **Unsupported work fails loudly or falls back at a graph boundary.**
   - A fallback is an explicit subgraph call, not a raw tensor smuggled through the IR.
   - The compiler never silently produces a mixed graph.

8. **Symbolic shapes are a first-class value from Tensor IR onward.**
   - Concrete shapes may be used as a specialization during first codegen.
   - The representation must not assume concreteness.

9. **Determinism is a property to record, not to assume.**
   - Reductions that change order under fusion/fission are allowed to differ within tolerance.
   - Any operation that must be bit-exact must be marked, and passes may not reorder it.

10. **The compiler is not allowed to mutate the user's environment, weights, or model.**
    - See Section 0. This includes tests and benchmarks.

### 5.2 Pipeline overview with stage outputs

| # | Stage | Input | Output | Primary question answered |
|---|---|---|---|---|
| 1 | Dynamo capture | user module + example inputs | FX graph | What Python-level program is being compiled? |
| 2 | AOTAutograd (inference) | FX graph | functionalized forward graph + lifted params | What is the pure tensor program and what are its inputs/constants? |
| 3 | Frontend lowering | functional graph | Tensor IR + Compute IR values | What does each aten op mean? |
| 4 | Shape analysis | Tensor/Compute IR | `ShapeEnv` + constraints + inferred meta | What shapes/dtypes/broadcasts are valid, and what is provable? |
| 5 | Decomposition | Tensor/Compute IR | Tensor IR primitives | What are the primitive operations? |
| 6 | Loop formation | Tensor IR | per-op Loop IR phases | What loop nests execute each primitive? |
| 7 | Fusion + global loop opts | per-op phases | imperative super-program with phases/barriers | What can share a launch and what must synchronize? |
| 8 | Fission | super-program | final Loop IR kernels + workspaces | Where are the real kernel boundaries? |
| 9 | Block scheduling | per-kernel Loop IR | Block IR | What tile/warp/smem/staging plan does each kernel use? |
| 10 | Triton lowering | Block IR | Triton Blocked IR | What `tl.*` program expresses the schedule? |
| 11 | Autotune | Triton Blocked IR + configs | selected config | Which legal configuration is fastest for this target/shape class? |
| 12 | Codegen + wrapper | selected Triton IR | Python Triton source + runtime callable | How is it launched and bound? |
| 13 | Validation | all stages | parity + perf reports | Is it correct and is it fast? |

The boundary that matters: **steps 6–8 are one optimization region**; steps 9–11 are another.
No tile decision from 9–11 may flow backward into 6–8.

### 5.3 Frontend contract

#### Capture

- Entry point remains `torch.compile(..., backend=bite_compile)` for the first stage.
- `bite_compile(gm, example_inputs)` calls `aot_autograd` with an inference compiler and a forward
  compiler. Training/backward is out of scope.
- The frontend must be able to run in a diagnostic mode that returns the original `gm` (current
  behavior) while the pipeline is incomplete. That mode is explicit, not the default once a real
  wrapper exists.
- Use `torch.export` / `run_decompositions` or an explicit decomposition table when possible, so
  the compiler does not hand-lower every aten overload. The lowering registry remains for ops that
  need gBite-specific semantics.

#### What the frontend must produce

A single graph object containing:

- input nodes with name, shape, dtype, device, and a stable position;
- constant/parameter nodes with identity, shape, dtype, and a binding path;
- op nodes with a dialect tag, operands, attributes, and output values;
- output nodes in the exact order PyTorch expects;
- metadata for aliasing/mutation (first stage: reject mutation or handle it explicitly);
- provenance from each IR node back to the FX node for diagnostics.

#### Frontend rules

- `placeholder` adds a graph input. It does not return an anonymous `TensorType`.
- `get_attr` adds a constant/parameter node. It does not return the real `nn.Parameter`.
- `call_function` looks up a lowering that returns IR values. A missing lowering is either:
  - an explicit error in strict mode, or
  - an explicit fallback node that wraps the original FX subgraph in strict mode-aware form.
- `call_method` / `call_module` must either lower or fail; `pass` is not acceptable.
- The frontend never prints ops as its primary output. Debug dumps go through a separate,
  opt-in diagnostic layer.
- The frontend does not decide fusion, tiling, or kernel boundaries.

#### Op routing table

Every aten op that is accepted must be classified as one of:

| Route | Meaning | Example |
|---|---|---|
| `compute` | becomes a semantic Compute IR op with `decompose()` and `schedule()` | `aten.linear`, `aten.softmax.int`, `aten.layer_norm` |
| `tensor` | becomes a Tensor IR primitive directly | `aten.add.Tensor`, `aten.mul.Tensor`, `aten.mean.dim` |
| `layout` | becomes a metadata-only index-map/view op | `aten.view`, `aten.permute`, `aten.expand`, `aten.slice` |
| `constant` | becomes a constant node or graph input | `get_attr`, `lift_fresh_copy`, parameter access |
| `fallback` | explicitly calls eager on a subgraph | unsupported custom op, first-stage gap |
| `reject` | compile error with a clear message | mutation patterns not yet supported |

This table lives next to the lowering registry and is tested. "Whatever the registry caught" is not
an architecture.

#### Frontend acceptance criteria

- A BERT encoder graph lowers with zero mixed IR/eager values.
- Every IR value has a resolvable producer and inferred shape/dtype.
- Unsupported ops produce a readable error naming the FX node and target.
- The diagnostic mode can still return a runnable `gm`.
- The strict mode produces a graph, not a printed op list.

### 5.4 Graph and value model

The graph container is shared by all dialects. Minimum API:

```python
class Graph:
    inputs: list[Value]
    constants: dict[str, Value]
    outputs: list[Value]
    nodes: list[Node]                 # topological order

    def add_input(name, shape, dtype, device) -> Value: ...
    def add_constant(name, tensor, binding_path=None) -> Value: ...
    def add_node(op, operands, attrs=None) -> Value | tuple[Value, ...]: ...
    def replace_all_uses(old, new) -> None: ...
    def remove_node(node) -> None: ...
    def topological_sort() -> None: ...
```

`Value` carries:

```python
@dataclass
class Value:
    id: int
    producer: Node | None            # None for graph inputs/constants
    users: list[tuple[Node, int]]
    shape: tuple[Dim | int, ...]
    dtype: torch.dtype
    device: torch.device
    layout: Layout | None            # stride/order facts, optional at first
    is_constant: bool
```

`Node` carries:

```python
@dataclass
class Node:
    id: int
    op: Op
    operands: list[Value]
    attrs: dict[str, Any]
    outputs: list[Value]
    provenance: FxProvenance | None
```

Required graph queries:

- `producer(value)`, `users(value)`;
- `topological_order()`;
- `live_values_at(program_point)`;
- `structural_key()` for caching;
- `verify()`: every use has a producer, types match, no cycles, all outputs reachable.

`structural_key()` must include op kind, attributes that affect semantics, operand ids after
canonicalization, shapes/dtypes under a chosen abstraction, and constant identity. It must exclude
debug names and source locations.

### 5.5 Tensor IR contract

Tensor IR is the real program representation after the frontend. It is an SSA dataflow graph of
tensor primitives.

#### Op families

| Family | Ops | Notes |
|---|---|---|
| Elementwise | `Add`, `Sub`, `Mul`, `Div`, `Pow`, comparisons, `Tanh`, `Exp`, `Log`, `Gelu`, `Silu`, `Where`, casts | Broadcasting is explicit in inferred shapes; dtype promotion is centralized. |
| Reduction | `Sum`, `Max`, `Min`, `Mean`, `ArgMax` | Axis list, keepdim, dtype, and initial value are explicit. |
| Layout / index-map | `View`, `Reshape`, `Flatten`, `Squeeze`, `Unsqueeze`, `Transpose`, `Permute`, `Expand`, `Repeat`, `Slice`, `Broadcast` | Metadata-only whenever possible; otherwise an explicit materializing op. |
| Gather / scatter | `Index`, `IndexPut`, `EmbeddingLookup`, `Gather`, `Scatter` | Dynamic indexing is a first-class family; it gates fusion. |
| Contraction | `Matmul`, `BatchedMatmul`, `Linear` (post-decomposition form) | K extent and batch dims explicit; epilogue applied by fusion or Compute IR. |
| Construction | `Empty`, `Zeros`, `Ones`, `Full`, `Arange`, `Rand` | Random is non-deterministic and flagged. |
| Structural | `Tuple`, `GetItem`, `Output` | Output arity is explicit. |

#### Every Tensor IR op must implement

```python
class TensorOp:
    def infer_output_meta(self, operands: list[Value], attrs) -> list[Meta]: ...
    def forward(self, *arrays, attrs) -> list[np.ndarray] | np.ndarray: ...
    def decompose(self) -> list[Node]: ...        # optional; identity if primitive
    def structural_attrs(self) -> dict: ...       # semantic attrs only
```

- `infer_output_meta` returns shape and dtype. It may consult `ShapeEnv`.
- `forward` is the reference executor. It must use numpy or torch, never Triton.
- `decompose` is required for ops that are not primitive at this stage.
- Broadcast validation and dtype promotion are shared helpers, not reimplemented per op.

#### Tensor IR invariants

- Ops are pure. Mutation is represented by explicit `IndexPut`/`Scatter` and tracked.
- Every operand is an IR value. Constants are values.
- Views are represented as index maps with a provenance link to the base value. A view does not
  copy unless a pass decides to materialize it.
- Reduction axes are normalized to non-negative axes at construction.
- Matmul/linear shape rules (batch broadcasting, K equality) are checked at inference time.
- Unsupported dtype/device combinations fail at inference time, not in codegen.

#### Reference executor

The Tensor IR interpreter runs the graph in topological order with numpy/torch arrays. It is the
first correctness oracle. It must support:

- all Tensor IR primitives in the supported set;
- deterministic seeds for random ops;
- comparison utilities with dtype-aware tolerances;
- per-node output capture for debugging.

### 5.6 Compute IR contract

Compute IR preserves semantic operations that should not be decomposed before scheduling.

Initial set: `Linear`, `Matmul`, `BatchedMatmul`, `Softmax`, `LayerNorm`, `Embedding`, and
`Attention` only if a fused pattern is implemented (otherwise attention stays decomposed).

Every Compute IR op provides:

```python
class ComputeOp:
    def infer_output_meta(self, operands, attrs) -> list[Meta]: ...
    def decompose(self, shape_env) -> list[Node]: ...     # generic path
    def schedule(self, target, shape_env) -> BlockPlan | None: ...  # direct path
    def can_fuse(self, producer_or_consumer, shape_env) -> bool: ...
```

Rules:

- Keeping a Compute op is a **choice made by fusion/scheduling**, not a permanent state.
- If a Compute op has no direct schedule for the target, it must decompose before Block IR.
- Decomposition must preserve semantics, including eps, affine flags, bias, and dtype behavior.
- `Softmax` decomposition must be numerically stable (max subtraction, exp, sum, divide) and must
  expose the reduction structure so fusion can use it.
- `LayerNorm` decomposition must expose mean/variance reductions and the affine transform.
- `Embedding` decomposition must expose the gather and any padding/norm post-processing.
- `Linear` decomposition must expose `matmul + bias`; epilogue fusion happens on the Compute form
  when possible.
- `Matmul`/`Linear` must declare whether a transposed operand is a view or a materialized layout.

Compute IR is a *pre-decomposition dialect* and a *pattern anchor*. It is not a second graph.

### 5.7 Decomposition contract

- Runs after frontend lowering and initial shape inference, before Loop formation.
- Input: mixed Compute + Tensor IR. Output: Tensor IR primitives only, except Compute ops that
  are explicitly retained for direct scheduling.
- Decomposition is deterministic and idempotent.
- Each rule is local and semantics-preserving; no rule may depend on a specific shape unless the
  shape is a proven constraint.
- Rules must preserve dtype behavior exactly (including upcasts in reductions and softmax).
- Rules must not introduce raw constants without registering them.
- After decomposition, `graph.verify()` runs, and Tensor IR reference execution is compared
  against the pre-decomposition reference for the supported corpus.
- Decomposition is where the aten → primitive table becomes explicit. Known gaps in the current
  lowering registry (`where` condition, softmax wrapper, dropout duplication, missing dtype) are
  fixed here or earlier, not worked around later.

### 5.8 Shape analysis and `ShapeEnv`

Shape analysis is a cross-cutting service. It is not a pass that runs once and disappears.

#### Representation

- `Dim`: either a concrete `int`, a symbolic `SymDim`, or a composite expression.
- `SymDim` has an id, a name, and a provenance (which FX symbol or runtime argument it came from).
- `ShapeExpr`: affine and simple non-affine expressions over `Dim`:
  `a*x + b`, `x*y`, `(x + d - 1) // d`, `min/max`, `floordiv`, `mod`.
- `Constraint`: equality, divisibility, bound, and alignment facts.
- `ViewFact`: metadata mapping from a view value to its base value and index map.

#### Required queries

```python
env.is_equal(dim_a, dim_b) -> bool
env.is_divisible(dim, factor) -> bool
env.bound(dim) -> (lo, hi) | None
env.simplify(expr) -> expr
env.prove(constraint) -> bool
env.guard_set(program) -> list[Constraint]   # minimum runtime checks for the wrapper
env.classify(program, runtime_shape) -> Bucket | None
```

#### Where shape facts are used

| Consumer | Use |
|---|---|
| Tensor IR inference | output shapes, broadcast legality, reshape validity, matmul legality |
| Loop formation | loop bounds, reduction extent, affine index expressions |
| Fusion | shared iteration domains, broadcast compatibility, reduction compatibility |
| Fission | static vs dynamic workspace sizes, resource estimates |
| Block IR | tile divisibility, mask elision, vector width, `tl.dot` legality |
| Autotune key | shape class, not exact shape where possible |
| Wrapper | bucket selection and runtime argument packing |

#### Provenance and guards

- Use PyTorch `SymInt`/`ShapeEnv` at the frontend where convenient, but wrap it behind a thin
  interface. Do not let internal PyTorch symbolic APIs leak into every pass.
- "No guards" in this document means **no backend-added per-shape recompilation inside a shape
  class**. It does not mean deleting correctness checks.
- The wrapper must still validate that the incoming shape belongs to the compiled class. This is
  bucket dispatch.
- Inside a kernel, a runtime check may be eliminated only when a constraint proves it redundant.
- The minimum guard set is derived from the program's constraints, not hand-written per model.

#### Failure behavior

- If a shape fact cannot be proven, the compiler must choose a conservative legal lowering
  (masks, dynamic loops), not assume the fact.
- If a symbolic expression cannot be represented, the frontend must fail with the responsible FX
  node and expression.
- Static-only first stage is allowed, but it must be implemented as a specialization of the
  symbolic representation, not as a separate concrete-only codepath that later has to be replaced.

### 5.9 Loop IR contract

#### Shape of the program

Loop IR is one **imperative bulk-synchronous super-program**. It is a sequence of phases separated
by barriers. It is not a DAG of independent loop nests and it is not a single Triton launch.

```text
Program
  shape_params: [B, S, H, ...]                 # runtime ints
  buffers:
    inputs:    [x, mask, ...]
    constants: [w_qkv, b_qkv, ...]
    outputs:   [y, ...]
    workspaces:[tmp_0, tmp_1, ...]
  body:
    Phase p0:
      Parallel over (b, s):
        values = ...
        reduce over h -> partial
        store partial to workspace
    Barrier
    Phase p1:
      Parallel over (b, s):
        load partials
        reduce -> row_stat
        store row_stat
    Barrier
    ...
```

The program owns all buffers. Values that cross a barrier are **global buffers**; values that do not
are phase-local SSA temporaries.

#### Core constructs

| Construct | Meaning | Notes |
|---|---|---|
| `Program` | whole super-program | owns params, buffers, body, target-independent |
| `Phase` | parallel region | begins after the previous barrier |
| `Barrier` | grid-wide sync + memory fence | must become a launch after fission |
| `Parallel(domain)` | parallel iteration space | later maps to blocks/threads |
| `Serial(domain)` | sequential loop | ordering, accumulation, dynamic repetition |
| `Reduce(axis, op, scope)` | associative reduction | scope is `block`, `phase`, or `grid` |
| `Load(buffer, index)` | global read | index expression over loop vars |
| `Store(buffer, index, value)` | global write | aliasing tracked |
| `Alloc(scope, shape)` | temporary/workspace allocation | scope: `register`, `shared`, `global` |
| `If(cond)` / `Select` | predication | condition must be a scalar or broadcastable mask |
| `Repeat` / `While` | program-level repetition | used when a loop contains a barrier |
| `Call` | opaque reference call | only for explicit fallback or external kernels |

#### Invariants

1. **No barrier inside a device loop.**
   - Triton has no grid-wide sync.
   - A loop that needs a barrier is a program-level `Repeat`/`While` whose body contains phases
     and barriers. It becomes a host-side loop of launches after fission, or a persistent kernel in
     a later stage.
   - `Barrier` is only legal directly in a `Phase` sequence or a program-level loop body.

2. **Phase-local values cannot cross a barrier.**
   - If a value is used after a barrier, it must be stored to a global buffer before the barrier
     and loaded after it.
   - The IR verifier checks this. Fission is not allowed to guess.

3. **Every global write is visible before the barrier.**
   - A barrier implies a memory fence for all global buffers written before it.
   - Read-after-write across a barrier is legal only through a global buffer.

4. **Reduction scopes are explicit.**
   - `block` reductions become `tl.sum`/`tl.max`-style ops inside one program instance.
   - `phase`/`grid` reductions use the canonical two-phase form (see below).
   - The scope is a semantic property, not a tile-size hint.

5. **Loop bounds are affine or provably bounded.**
   - Dynamic bounds are symbolic expressions from `ShapeEnv`.
   - A non-affine bound requires an explicit `While` or a documented exception.

6. **Index expressions are explicit.**
   - No op may hide an arbitrary Python-level index. All accesses are `Load`/`Store` with index
     expressions over loop variables and shape params.
   - This is what makes vectorization, mask elision, and codegen possible.

7. **Parallel and Serial are distinct.**
   - `Parallel` promises independence across its domain.
   - `Serial` promises ordering; no pass may parallelize it without proving independence.
   - This distinction is required for fission to know what can become a kernel and what must stay
     sequential.

8. **Workspaces are declared, not discovered during codegen.**
   - Workspace buffers are allocated in Loop IR before fission or created by fission with explicit
     shape/dtype/lifetime metadata.
   - Codegen only binds them.

#### Reduction policy for the first stage

Use the **canonical two-phase reduction**:

```text
Phase A:  Parallel over output tiles:
            partial = reduce over chunk
            store partial to workspace
Barrier
Phase B:  Parallel over output tiles:
            load partials
            final = combine(partials)
            store final
```

Why:

- It is correct independent of the eventual block mapping.
- It exposes the barrier so fission is mechanical.
- Block IR can later fuse A and B into one kernel when the reduction fits within a block, without
  changing Loop IR semantics.
- It avoids making fission depend on target thread counts in the first stage.

The cost is extra workspaces before fusion/Block IR. That is acceptable. The alternative
(target-aware fission) is a later optimization, not the starting design.

#### Construction order

Build from per-op phases upward, never from "everything fused" downward:

1. Lower each Tensor IR primitive / Compute IR op to its own `Phase`.
2. Form the dependency graph between phases using Tensor IR values.
3. Insert a `Barrier` wherever a dependency crosses a parallel phase boundary.
4. Fuse adjacent phases when legal (Section 5.10).
5. Remove barriers that fusion makes unnecessary.
6. Run loop-level rewrites (interchange, unroll legality, vectorization legality, CSE).
7. The resulting program is the super-program. It is the fusion *limit*, not the starting invariant.

This gives a correct baseline immediately: each op is a phase, fission is trivial, and the
interpreter is easy. Fusion then removes barriers where it can prove they are unnecessary.

### 5.10 Fusion and global loop optimization

#### Goal

Maximize work per launch **legally**, not "one kernel at any cost." The output is a partition of the
super-program into fusion groups, where each group can execute as one kernel after fission.

#### Fusion kinds

| Kind | Example | Legality core |
|---|---|---|
| Pointwise chain | `add -> mul -> gelu` | same iteration domain, no reduction between, compatible broadcast |
| Reduction producer → consumer | `sum(x) -> div` | consumer reads finalized reduction; can stay in one kernel if reduction is block-scoped |
| Matmul + epilogue | `linear -> bias -> gelu` | epilogue iterates over matmul output tile; no cross-tile dependency |
| Multi-output siblings | two consumers of one producer | producer must be materialized once or recomputed; outputs independent |
| Layout-only chain | `view -> permute -> reshape` | index maps compose; no materialization |
| Compute IR pattern | `softmax`, `layer_norm` | direct schedule exists and is legal for target |

#### Fusion gates

Fusion must reject when any of these hold unless the pass can prove a legal transformation:

- incompatible reduction axes or scopes;
- a consumer needs a producer's finalized grid reduction;
- matmul tile/K-loop incompatibility (different K blocking, split-K, or layout);
- softmax/multi-pass statistics that require a barrier;
- layout conflict that would force an expensive transpose between producer and consumer;
- combined live range exceeds register/shared-memory budget;
- dynamic gather/scatter that cannot be tiled with the consumer;
- atomic or non-deterministic operation that cannot be reordered;
- output aliasing/mutation that would change observable order.

These gates are evaluated with `ShapeEnv`, not with guessed concrete shapes.

#### What Loop-level optimization may decide

Allowed before fission:

- fusion groups and phase boundaries;
- loop formation, interchange, and collapse where legality is independent of tile size;
- common subexpression elimination and dead code elimination;
- recompute-vs-materialize for cheap producers;
- vectorization *legality* (e.g. contiguous access, alignment proven);
- reduction scope (`block` vs `phase`/`grid`) at the semantic level;
- workspace lifetime and liveness.

Not allowed before fission:

- concrete tile sizes;
- warp counts / thread mapping;
- shared-memory staging strategy;
- `tl.dot` shape selection or split-K factor;
- autotune configuration;
- Triton-specific masks or pointer arithmetic.

#### Acceptance criteria

- For the supported corpus, the fused super-program and the naive per-op phase program produce
  equal results within tolerance under the Loop IR interpreter.
- Every fusion group is either a single phase or a barrier-separated set with explicit live-outs.
- No fusion decision is justified only by a hard-coded shape.
- The pass can produce 1..N groups; it never assumes N == 1.

### 5.11 Fission contract

Fission runs at the end of Loop IR, after fusion and loop-level optimization, and **before** any
per-kernel Block IR tiling or autotuning.

#### Mandatory split points

1. Every `Barrier` that remains after fusion.
2. Any resource limit that the combined group cannot satisfy.
3. Any layout/Triton constraint that cannot be expressed in one program.
4. Any occupancy cliff where serializing phases would be worse than a launch.
5. Any program-level `Repeat`/`While` boundary that must become a host loop.

#### Required analysis

For each boundary, compute:

- **live-outs**: values defined before the boundary and used after it;
- **live-ins**: values that must be loaded after the boundary;
- **materialization decision**: workspace buffer vs recompute;
- **workspace metadata**: shape (symbolic or concrete), dtype, alignment, lifetime;
- **multi-output feasibility**: can the producer write several outputs in one kernel?
- **aliasing**: does a workspace alias an input/output or another workspace?
- **barrier necessity**: can the barrier be removed because fusion made the dependency local?

#### Materialization rules

- Cross-barrier values must become global workspaces.
- A cheap producer may be recomputed instead of materialized if:
  - recomputation is legal and deterministic;
  - the producer's inputs are still live;
  - the cost model (or first-stage heuristic) says it is cheaper;
  - it does not increase peak live range beyond the budget.
- Recomputed values must not be observable (no side effects).
- A workspace may be reused after its last use; liveness must prove non-overlap.
- Outputs that PyTorch expects as distinct tensors must not alias unexpectedly.

#### Output of fission

A list of `Kernel` objects, each with:

- a Loop IR body containing exactly one phase sequence with no remaining grid barriers;
- input/output/workspace buffer bindings;
- shape parameters used by the kernel;
- a structural key for caching;
- provenance back to the super-program phases.

The super-program is retained for debugging and for equivalence checking. Fission is a
transformation, not a destructive rewrite of the only copy.

#### Acceptance criteria

- The concatenation of fissioned kernels, executed in order with workspace allocation, matches the
  super-program interpreter within tolerance.
- Every cross-kernel value has a declared workspace or a proven recomputation.
- No tile/warp/autotune decision exists in the fission output.
- Fission is deterministic for a given program, target class, and policy.

### 5.12 Block IR contract

Block IR is the target-agnostic schedule for one kernel. It answers "how do we map this kernel onto
a GPU" without mentioning Triton syntax.

#### Contents

- grid extents and program-id decomposition;
- block/tile shapes per loop level;
- thread/warp mapping;
- shared-memory allocations and staging (cp.async/TMA/pipelining as abstract operations);
- register-pressure strategy (e.g. accumulator blocking);
- reduction strategy (intra-block, split-K, two-pass) consistent with Loop IR scope;
- vectorization width and alignment assumptions;
- mask/boundary strategy;
- layout/order choices for operands and outputs;
- epilogue placement.

#### Target description

Block IR consumes a `Target` record:

```python
@dataclass
class Target:
    name: str                    # e.g. "cuda"
    sm_version: tuple[int, int]
    max_threads_per_block: int
    max_shared_memory: int
    warp_size: int
    supports_tensor_cores: bool
    supported_dtypes: set[torch.dtype]
    triton_version: str
```

The target record is data, not `if` statements scattered through passes. First-stage target is one
NVIDIA CUDA class; the interface must allow more.

#### Rules

- Block IR may specialize on concrete shapes, but must also carry symbolic extents and emit masks
  when constraints are insufficient.
- Mask elision requires a proof from `ShapeEnv`, not a guess.
- Tile choices come from a config enumeration policy, not from semantic passes.
- Block IR must preserve the Loop IR reduction scope; it may choose a more specific implementation
  only if it is semantically equivalent.
- Block IR must not import Triton or reference `tl.*`.
- Block IR must be serializable for caching and debugging.

### 5.13 Triton Blocked IR contract

Triton Blocked IR is the backend-specific expression of Block IR. It should be close enough to
Python Triton that codegen is mechanical.

#### Constructs

- `program_id(axis)`, `num_programs(axis)`;
- `arange(start, end)`, `full`, `zeros`;
- `load(ptr, mask, other, cache_modifier, eviction_policy)`;
- `store(ptr, value, mask)`;
- `dot(a, b, acc, input_precision)`;
- `sum`, `max`, `min`, `xor_sum` with axis;
- `where`, comparisons, casts, math ops;
- `static_range`, `range`;
- block pointers / tensor descriptors when the target supports them;
- `atomic_add` only for explicitly approved patterns;
- `barrier` only if a cooperative launch is implemented (not first stage).

#### Layout information

Each tensor value in Triton Blocked IR carries:

- shape (block shape, not logical tensor shape);
- dtype;
- layout/order (row-major/column-major/blocked);
- mask (or `None` if proven full);
- alignment/divisibility facts used for vectorization.

#### Rules

- No Python control flow at this level except structured loops and `If`.
- All indices are explicit expressions over program ids, aranges, and shape params.
- Every load/store has an explicit mask or a proven-full flag.
- `tl.dot` legality (dtype, M/N/K constraints, layout) is checked before emission.
- Codegen is a pure function of this IR plus the target. No hidden state.
- The IR must be printable as a stable textual form for golden tests.

### 5.14 Autotuning contract

Order is fixed:

1. Fission produces final kernels.
2. Block IR produces a legal schedule (or a legal family).
3. Enumerate legal configs per kernel and target.
4. Autotune a bounded subset per shape class.
5. Select and cache the winner.
6. Lower the selected config to Triton Blocked IR and codegen.

#### Config space (initial)

- tile sizes per loop level;
- num warps;
- num stages (pipelining);
- vector width (when not forced by alignment);
- split-K factor for matmul/reduction;
- reduction strategy;
- epilogue fusion on/off where legal;
- `maxnreg` / occupancy hints if supported.

#### Cache key

`hash(structural_kernel_key, target_id, shape_class, config_id, compiler_version)`

- `shape_class` is derived from `ShapeEnv` constraints, not exact runtime shape, when possible.
- Exact-shape entries are allowed as a fallback.
- The cache is content-addressed and persistent across processes.
- A cache miss triggers compile; a hit must not recompile.

#### First-stage policy

- If autotuning is not yet implemented, use a deterministic heuristic table and still record the
  config in the cache key.
- Never block correctness on autotuning. A kernel with a default config is valid.
- Autotuning is per final kernel, never across fission boundaries.

### 5.15 Codegen and wrapper contract

#### Codegen

- Input: Triton Blocked IR + selected config + target.
- Output: Python source for one or more Triton kernels, plus a manifest describing:
  - kernel names and order;
  - argument order and types;
  - constexpr values;
  - grid function;
  - workspace requirements;
  - shape-parameter order;
  - dtype/device metadata.
- Generated source must be deterministic and human-readable.
- No reliance on `torch.compile` internals at runtime beyond the callable contract.
- Compilation of Triton source is lazy and cached; failures report the kernel name and IR dump.

#### Wrapper

The callable returned to PyTorch must:

1. Validate or classify the incoming shapes against the compiled shape class.
2. Bind constants/parameters (per call or per compiled program).
3. Allocate outputs and workspaces, reusing buffers when lifetime permits.
4. Pass runtime shape parameters in a fixed order.
5. Launch kernels in fission order.
6. Return outputs in the exact structure PyTorch expects.
7. Handle input mutation/aliasing according to the frontend contract (first stage: reject or
   return updated inputs explicitly).
8. Never silently read out of bounds when a shape is outside the class.

#### "No guards" semantics

- The wrapper owns the minimum shape-class check. This is not optional; it is correctness.
- Inside kernels, checks are eliminated only where `ShapeEnv` proves them redundant.
- Dynamo may still guard on the `torch.compile` path. The backend cannot delete Dynamo's guards by
  returning a custom callable.
- If truly guard-free capture is required later, it must go through `torch.export` plus a
  gBite-owned entry point, and that is a separate milestone.

#### Fallback

- Unsupported graph regions compile to an explicit fallback call that executes the original FX
  subgraph (or eager op) and returns IR-compatible values through a boundary node.
- The fallback boundary is visible in the graph, counted, and reported.
- No raw tensor may leak past the boundary into an IR op.

### 5.16 Correctness harness and triangulation

The harness has four layers:

| Layer | Compares | Catches |
|---|---|---|
| L0 | Tensor IR reference vs eager PyTorch | frontend + decomposition bugs |
| L1 | Loop IR phase interpreter vs Tensor IR reference | loop formation + fusion bugs |
| L2 | Fissioned kernels vs super-program interpreter | fission + workspace bugs |
| L3 | Triton output vs Loop IR reference | Block IR + Triton codegen bugs |

Requirements:

- Every layer runs on CPU where possible (numpy/torch reference).
- GPU layers are user-run.
- Per-node/per-phase dumps are available on failure.
- Tolerances are dtype-aware: fp32 tight, fp16/bf16 looser, reductions documented.
- Random ops use fixed seeds.
- A minimum op corpus covers: broadcast, reduction keepdim, transpose/view, slice, embedding
  gather, matmul with batch, softmax, layer norm, residual add, and a full BERT encoder block.
- A "naive vs optimized" comparison is mandatory for every fusion/fission change.

---

## 6. Key design decisions and rationale

This section records decisions that must not be silently reversed during implementation.

### D1 — Keep the frontend direction; fix the value model

**Decision:** Continue with `torch._dynamo` → FX → `aot_autograd` → lowering registry, but make
the lowering produce IR values owned by a graph with shape/dtype inference.

**Why:** This is the standard shape of a `torch.compile` backend and matches how Inductor starts.
The frontend is not the hard part; the graph/value model is the missing piece.

**Rejected:** Throwing the frontend away and writing a custom tracer now. It would add work without
changing the backend problem.

**Consequence:** `fx.Interpreter` stays as a dispatcher. It stops being a printer of op objects.

### D2 — Tensor IR is the real program representation

**Decision:** After frontend lowering, Tensor IR (SSA dataflow with inferred meta) is the canonical
program. Compute IR is a dialect inside the same graph, not a parallel hierarchy.

**Why:** Every later pass needs producer/consumer identity, shapes, dtypes, and use lists. A flat
list of op tags cannot support decomposition, fusion, fission, or caching.

**Consequence:** Graph identity and `infer_output_meta` are milestone-critical, before any Triton
work.

### D3 — Keep semantic Compute IR ops, with two paths

**Decision:** `Linear`, `Matmul`, `Softmax`, `LayerNorm`, `Embedding` remain semantic ops until a
pass chooses either `decompose()` or `schedule()`.

**Why:** Decomposing early loses epilogue structure (`linear + bias + gelu`), stable-softmax shape,
and layer-norm reduction grouping. Keeping both paths lets the compiler choose.

**Rule:** A Compute op that has no direct schedule for the target must decompose before Block IR.

### D4 — Loop IR is one imperative bulk-synchronous super-program

**Decision:** Model the whole optimization region as one imperative program with phases and
barriers, not a DAG of loop nests. (This was the explicit "first approach" choice.)

**Why:** It gives a global view for fusion, loop interchange, recompute/materialize, and shape
legality before committing to kernel boundaries. It matches the "optimize globally, split late"
goal.

**Clarification:** The super-program is an IR abstraction. It is **not** a deployable single Triton
launch. Its barriers become launches after fission.

**Rejected:** A DAG of loop nests with producer/consumer edges. It avoids inventing a fake single
kernel, but it makes whole-region loop optimization and recompute decisions harder to express, and
it does not match the chosen design.

### D5 — Build fusion bottom-up, not top-down

**Decision:** Lower each op to its own phase, then fuse legally. The super-program is the *limit* of
fusion, not the starting invariant.

**Why:** Starting fully fused means the first program is wrong until barrier insertion and liveness
are perfect, and debugging is miserable. Bottom-up gives a correct baseline and a trivial fission
path immediately.

**Consequence:** `N == 1` is never assumed. The fusion pass returns a partition of 1..N groups.

### D6 — Fission is late, but before any block scheduling or autotuning

**Decision:** Fission runs at the end of Loop IR, after fusion and loop-level optimization, and
before per-kernel tiling, thread mapping, shared-memory staging, and autotuning.

**Why:** Tile sizes chosen for a super-program are wrong for the kernels it becomes. Autotuning
before fission tunes candidates that may never be legal together. Fission is a correctness and
resource decision; scheduling is a performance decision.

**Consequence:** Loop IR may decide loop order, fusion, interchange, and vectorization *legality*.
It may not decide tile sizes, warps, `tl.dot` shape, or split-K.

**Supersedes:** The earlier idea of performing fission at Triton Blocked IR. Fission at Triton
Blocked IR would either duplicate tiling logic or force re-scheduling. The final decision is fission
at the end of Loop IR, before Block scheduling.

### D7 — Canonical two-phase reductions first

**Decision:** Every reduction lowers to `partial reduce → Barrier → finalize` in the first stage.
Block IR may later fuse the two phases back into one kernel when the reduction fits in a block.

**Why:** Fission cannot know the eventual block mapping. Two-phase reductions are correct for any
mapping, expose the barrier, and keep fission mechanical.

**Later:** Target-aware fission may keep a reduction intra-block when the target constraints prove
it should. That is an optimization, not a change to the semantic model.

### D8 — No barrier inside a device loop

**Decision:** `Barrier` is illegal inside `Parallel`/`Serial` device loops. A loop that needs
grid-wide synchronization is a program-level `Repeat`/`While` around phases and barriers.

**Why:** Triton has no grid-wide sync. Pretending otherwise produces incorrect or uncompilable
code.

**Consequence:** Host-side loops of launches are the first-stage answer. Persistent cooperative
kernels are a later, separate project.

### D9 — Shape analysis is cross-cutting and BladeDISC-style

**Decision:** Carry a `ShapeEnv` with symbolic extents, equality/divisibility/bounds constraints,
and view facts. Use it in Tensor IR inference, Loop IR formation, fusion, fission, Block IR, and
wrapper dispatch.

**Why:** Shapes drive broadcast legality, mask elision, vector width, tile divisibility, workspace
sizing, and bucket selection. Retrofitting symbolic shapes after a concrete-only pipeline is
painful because every pass assumes concreteness.

**Consequence:** The first codegen path may specialize to concrete dimensions, but the
representation must be symbolic from Tensor IR onward.

### D10 — "No guards" means shape-class dispatch, not deleting checks

**Decision:** Compile a shape-polymorphic program for a constraint class. The wrapper validates or
classifies the runtime shape. No backend-added recompilation inside the class.

**Why:** Removing checks without symbolic shapes is a memory-safety bug. On the `torch.compile`
path, Dynamo still owns guards; the backend cannot delete them by returning a callable.

**Consequence:** The wrapper owns the minimum check. Kernels may eliminate checks only via proof.
A truly guard-free entry point requires `torch.export` plus a gBite-owned frontend, later.

### D11 — Reference executor before Triton

**Decision:** Every Tensor IR op has a numpy/torch `forward`, and Loop IR has a phase interpreter,
before meaningful Triton codegen.

**Why:** Without triangulation, every bug is a Triton bug. With it, frontend/decomposition,
fusion, fission, and codegen bugs are separable.

**Consequence:** L0–L3 correctness layers (Section 5.16) are part of the definition of done, not
optional test work.

### D12 — Fail loudly or fall back at a graph boundary

**Decision:** Unsupported ops are either a compile error in strict mode or an explicit fallback
node that calls eager on a subgraph. No mixed IR/eager values.

**Why:** Mixing representations produces type errors far from the real cause and makes shape
inference unsound.

**Consequence:** The fallback node is visible, counted, and reported. It is not a silent path.

### D13 — Inference first, NVIDIA first, BERT first

**Decision:** First stage is inference-only, NVIDIA CUDA through Triton, BERT-family transformer
inference. Training, CPU/ROCm/Metal/distributed, quantized checkpoints, and serving are out of
scope.

**Why:** A narrow vertical slice proves the pipeline. Breadth before correctness and codegen would
hide failures.

### D14 — Autotuning after fission and separate from legality

**Decision:** Fission → Block IR → enumerate legal configs → autotune per final kernel → cache →
codegen.

**Why:** This mirrors the proven separation in Emmy: passes enumerate legal alternatives, and
selection is a separate concern. It also avoids re-scheduling after fission.

**First-stage fallback:** Deterministic heuristic table with the same cache-key shape. Autotuning
can be added without changing interfaces.

### D15 — Emmy is a reference, not a template

**Decision:** Borrow the discipline (layered dialects, explicit invariants, one-kernel-per-`LoopOp`,
reference backends, legality-vs-performance separation), not the whole stack (evidence DB, priors,
goldens, serving runtime, `Fold` algebra).

**Why:** Emmy is a mature, broader system. Copying it now would front-load work that does not help
the first measurable gBite kernel.

### D16 — Inductor is the performance baseline

**Decision:** Benchmarks compare against eager and Inductor (`default`, `reduce-overhead`,
`max-autotune`). Emmy is a separate reference point/competitor in the broader space, not the direct
backend baseline.

**Why:** gBite is a `torch.compile` backend. Inductor is the thing users get if gBite does not
exist.

### D17 — Parameters are runtime inputs, not baked into kernels

**Decision:** AOTAutograd-lifted parameters and buffers become graph inputs/constant nodes with
binding paths. The wrapper binds them per compiled program or per call. Their values are not
embedded in Triton source.

**Why:** Baking weights into generated code means changing a checkpoint requires recompilation,
breaks shared kernels across model instances, and makes the cache unsound.

**Consequence:** `structural_key()` identifies constant *slots*, not weight bytes. A compiled
program can be reused with different weights as long as shapes/dtypes and the graph structure
match. Weight-dependent specialization, if ever added, must be explicit and keyed accordingly.

---

## 7. Risks, failure modes, and open questions

### 7.1 Highest-risk areas

| Risk | Why it matters | Mitigation |
|---|---|---|
| Shape/dtype propagation is incomplete | Every later pass becomes unsound; chains break | Make `infer_output_meta` mandatory before fusion work; property-test broadcast/reduce/matmul |
| Live-out analysis at fission | "It still creates correct results" is false without it | Implement liveness + workspace materialization with its own reference test before optimizing fusion |
| Reduction policy | Wrong scope makes fission incorrect or slow | Canonical two-phase first; scope explicit in IR; test both fused and split forms |
| Fusion legality | Aggressive fusion can be wrong or uncompilable | Partition, not boolean; explicit gates; naive-vs-optimized equivalence |
| Dynamic shape representation | Retrofitting is costly | Symbolic `Dim` from Tensor IR onward; concrete specialization is a mode |
| Triton codegen breadth | The actual compiler work is large | Narrow op corpus first; reuse Triton primitives; fail loudly on unsupported patterns |
| Performance expectations | Early numbers may be worse than Inductor | Compare like-for-like; count compile time separately; do not claim wins before kernels exist |
| Test environment | Agent cannot install anything | All model/GPU runs are user-run; provide exact commands |
| Current repo defects | Wrong lowerings mask deeper problems | Fix `where`, softmax/dropout wrappers, dtype reads, placeholders before adding passes |

### 7.2 Open questions

1. **Exact frontend capture:** Keep `torch.compile` + Dynamo for stage 1, and add `torch.export`
   later for guard-free entry, or support both from the start? Current plan: `torch.compile` first,
   `torch.export` later.
2. **Parameter handling:** Bind lifted parameters per call, or cache them per compiled program?
   Current plan: per compiled program with explicit rebinding support.
3. **Mutation:** Reject all input mutation in stage 1, or support the narrow "return updated input"
   pattern? Current plan: reject unless trivially expressible; document.
4. **Attention:** Decompose attention into matmul/softmax/matmul for BERT, or add an `Attention`
   Compute op with a fused schedule? Current plan: decompose first; add fused attention later.
5. **Reduction determinism:** Is bit-exact reduction required for any model? Current plan: no;
   tolerance-based parity, with a flag for deterministic mode later.
6. **Shape bucket granularity:** Constraint-class buckets (divisibility/alignment) or explicit
   shape ranges? Current plan: constraint classes, with exact-shape fallback.
7. **Autotune scope:** Per shape class or per exact shape in stage 1? Current plan: shape class when
   constraints allow; exact shape otherwise.
8. **Triton version pin:** Which Triton API surface is the baseline (block pointers, descriptors,
   `tl.dot` constraints)? Must be recorded in the target description and tested by the user.
9. **Fallback granularity:** Per unsupported op or per maximal unsupported subgraph? Current plan:
   maximal subgraph, so fallback overhead is bounded.
10. **Caching:** In-process only or persistent on disk? Current plan: persistent, content-addressed,
    keyed as in Section 5.14.

### 7.3 Anti-goals disguised as shortcuts

These are explicitly rejected even if they make an early demo work:

- returning `gm` and calling it compiled;
- printing ops instead of building a graph;
- mixing eager tensors with IR values;
- hard-coding BERT shapes in passes;
- deciding tile sizes inside fusion;
- assuming one kernel per model;
- deleting wrapper shape checks;
- claiming speedups from an eager fallback path;
- installing dependencies to make a test pass.

---

## 8. Milestones

Milestones are ordered by dependency. A milestone is done only when its acceptance criteria are
met and its evidence is recorded in this file (or a linked report). Status markers:

- `- [x]` done and verified
- `- [~]` in progress
- `- [ ]` not started
- `- [!]` blocked

No milestone requires the agent to install dependencies or run model/GPU tests. Where a milestone
needs execution, the acceptance evidence is a user-run command with its output recorded.

### M0 — Baseline audit and plan

- [x] Read the gBite and Emmy trees.
- [x] Record the current state and known defects (Section 1).
- [x] Agree on the pipeline, Loop IR model, late fission, and shape-analysis direction.
- [x] Write and consolidate this document.

**Acceptance:** `PLAN.md` exists, contains Sections 0–16, and is internally consistent.

**Track:** all / docs.

---

### M1 — Graph container and value model

**Goal:** Replace the flat `operations` list with a real graph that owns values.

**Deliverables**

- [x] `gBite/graph/`: `Graph`, `Node`, `Value`, `Meta`, `Layout` (or equivalent).
- [x] Graph API: `add_input`, `add_constant`, `add_node`, `replace_all_uses`, `remove_node`,
      `topological_sort`, `verify`, `structural_key`.
- [x] `producer`/`users` indexes maintained on every mutation.
- [x] Value identity is stable and printable.
- [x] Graph debug serialization (JSON/text dump) beyond `repr`.
- [x] `verify()` catches: missing producer, use before def, cycle, and ownership violations.
- [x] `verify()` catches arity/type mismatch for multi-output ops and dead outputs.

**Acceptance**

- [x] A two-op chain produces a graph with correct producer/use edges.
- [x] `verify()` fails on a hand-constructed missing producer and unsupported dtype.
- [x] `structural_key()` is stable across debug names and unstable when a semantic attribute changes.
- [x] `verify()` rejects unused node outputs unless `allow_dead=True`.

Frontend integration (`FxGraphLowering` returning graph values, no flat-list primary representation) is
tracked in M2 because it depends on the op routing and metadata work there.

**Depends on:** M0.  
**Track:** T1 (IR core), T2 (frontend).

---

### M2 — Frontend hardening and op routing

**Goal:** Make the FX → IR path sound and complete for the supported corpus.

**Deliverables**

- [x] `FxGraphLowering` returns graph values instead of op objects; the graph is the primary
      representation, not a flat `operations` list.
- [x] `placeholder` creates a graph input; `get_attr` creates a constant/parameter node.
- [x] `call_method` / `call_module` lower or raise; no `pass`.
- [x] Fix known lowering defects:
  - [x] `where` keeps the condition;
  - [x] `softmax` / `dropout` use correct op constructors;
  - [x] dropout is registered once;
  - [x] reductions read dtype from a valid source;
  - [x] slice/embedding/repeat carry complete attributes.
- [x] `OpRoute` table (compute / tensor / layout / constant / fallback / reject) with tests.
- [x] Strict mode raises `LoweringError` with FX node, target, and operand metadata.
- [x] Fallback mode inserts an explicit fallback node around a maximal subgraph.
- [x] Diagnostic mode still returns the runnable `gm`.
- [x] Remove per-op `print` from the compile path; add `gBite/frontend/debug.py` dump instead.

**Acceptance**

- [x] Every BERT encoder aten target used by the fixture is either lowered or explicitly rejected.
- [x] A chain through `mean` no longer raises an `AttributeError` on dtype.
- [x] A graph with an unsupported op fails at the responsible node, not later in codegen.
- [x] `rg "print\(" gBite/frontend` shows no compile-path prints.
- [x] The fallback node appears in the graph and in the diagnostic report.

**Depends on:** M1.  
**Track:** T2.

---

### M3 — Tensor IR metadata and reference executor

**Goal:** Every Tensor IR op has shape/dtype inference and a numpy/torch reference.

**Deliverables**

- [x] `infer_output_meta` for all supported elementwise, reduction, layout, gather, and contraction
      ops.
- [x] Shared dtype-promotion and broadcast helpers.
- [x] `forward` for all supported ops.
- [x] `TensorInterpreter` executing a graph in topological order.
- [x] Per-node output capture and comparison utilities.
- [x] Op corpus: broadcast, reduce/keepdim, view/permute, slice, embedding, matmul batch, softmax,
      layer norm, residual add.
- [x] Tests for shape/dtype inference against PyTorch meta, and for `forward` against eager.

**Acceptance**

- [x] Tensor IR reference matches eager for the op corpus on CPU.
- [x] Inference rejects illegal broadcast, reshape, and matmul-K mismatches.
- [x] Inference is total for the corpus: no `None` shape or dtype.
- [x] No op reads an attribute from the wrong op class.

**Depends on:** M1, M2.  
**Track:** T1, T5 (reference executor).

---

### M4 — Compute IR and decomposition

**Goal:** Connect the semantic dialect to Tensor IR with an explicit pass.

**Deliverables**

- [x] Compute op constructors carry full semantics: eps, affine, bias, padding, norm, dtype.
- [x] `decompose()` for `Linear`, `Matmul`, `BatchedMatmul`, `Softmax`, `LayerNorm`, `Embedding`.
- [x] `schedule()` hook returning `None` until Block IR exists (explicit, not missing).
- [x] Decomposition pass with a rule table and deterministic order.
- [x] Stable-softmax, layer-norm, embedding, and linear+bias decompositions tested against eager.
- [x] `graph.verify()` after decomposition; compute ops retained only when explicitly marked.

**Acceptance**

- [x] `softmax` decomposition matches PyTorch within fp32 tolerance, including large logits.
- [x] `layer_norm` decomposition matches PyTorch for affine and non-affine cases.
- [x] `linear` decomposition preserves bias and transposed-weight semantics.
- [x] Decomposition is idempotent.
- [x] Decomposed graph passes Tensor IR reference on the corpus.

**Depends on:** M3.  
**Track:** T1, T3 (decomposition).

---

### M5 — Shape analysis and `ShapeEnv`

**Goal:** Carry symbolic shapes and constraints through Tensor IR.

**Deliverables**

- [x] `Dim`, `SymDim`, `ShapeExpr`, `Constraint`, `ViewFact`.
- [x] Frontend bridge from PyTorch `SymInt`/`ShapeEnv` (thin wrapper, no leakage into passes).
- [x] `is_equal`, `is_divisible`, `bound`, `simplify`, `prove`.
- [x] Shape inference uses `ShapeEnv`; concrete specialization is a mode.
- [x] Constraint collection from broadcasts, views, reshapes, matmul dims, and runtime inputs.
- [x] Bucket classification and a minimum-guard set for the wrapper.
- [x] Tests: symbolic reshape, broadcast equality, divisibility through a matmul, bound propagation.

**Acceptance**

- [x] The same graph compiles for two sequence lengths without changing the IR structure.
- [x] `S % 16 == 0` is provable when a runtime input carries that constraint.
- [x] A mask is elided only when divisibility is proven; otherwise it remains.
- [x] Unsupported symbolic expressions fail with the responsible expression.
- [x] Concrete-only mode is implemented as specialization, not a separate graph builder.

**Depends on:** M3.  
**Track:** T4 (shape analysis), T2.

---

### M6 — Imperative Loop IR core and interpreter

**Goal:** A correct bulk-synchronous super-program and a phase interpreter.

**Deliverables**

- [x] Loop IR types: `Program`, `Phase`, `Barrier`, `Parallel`, `Serial`, `Reduce`, `Load`,
      `Store`, `Alloc`, `If`, `Repeat`, `While`, `Call`.
- [x] Buffer model: inputs, constants, outputs, workspaces.
- [x] Verifier: no barrier in a device loop, no phase-local value across a barrier, typed
      load/store, all buffers declared.
- [x] Phase interpreter executing phases in order with barrier memory semantics.
- [x] Textual printer for programs and phases.
- [x] Tests: two-phase reduction, pointwise phase, serial accumulation, `Repeat` with barrier.

**Acceptance**

- [x] The interpreter runs a hand-written phase program and matches a numpy reference.
- [x] The verifier rejects a phase-local value used after a barrier.
- [x] The verifier rejects a barrier inside `Parallel`/`Serial`.
- [x] `Repeat` with a barrier executes as a host-level loop, not a device loop.
- [x] Loop IR contains no Triton or tile-size references.

**Depends on:** M1, M3.  
**Track:** T1, T5.

---

### M7 — Per-op Loop formation and super-program assembly

**Goal:** Lower Tensor IR primitives to phases and assemble the super-program bottom-up.

**Deliverables**

- [x] Lowering for elementwise, reduction, layout, gather, and matmul primitives to `Phase`s.
- [x] Canonical two-phase reduction lowering.
- [x] Dependency graph between phases from Tensor IR values.
- [x] Barrier insertion at every cross-phase parallel dependency (initial conservative form).
- [x] Super-program assembly with program-level `Repeat` where a barrier is inside a loop.
- [x] Per-op equivalence tests: each primitive phase matches Tensor IR reference.

**Acceptance**

- [x] Each supported tensor op lowers to a valid phase program.
- [x] The naive "one phase per op" program matches Tensor IR reference on the corpus.
- [x] Every cross-phase value is a global buffer.
- [x] No tile/warp/autotune decision appears in the output.
- [x] A BERT encoder block assembles into a super-program without verifier errors.

**Depends on:** M6, M4, M5.  
**Track:** T3, T1.

---

### M8 — Fusion and loop-level optimization

**Goal:** Fuse legally and remove barriers where proven unnecessary.

**Deliverables**

- [x] Fusion pass returning a partition of 1..N groups.
- [x] Pointwise, reduction-producer, matmul-epilogue, and multi-output fusion patterns.
- [x] Explicit legality gates from Section 5.10, evaluated with `ShapeEnv`.
- [x] Loop interchange, CSE, DCE, recompute-vs-materialize at the semantic level.
- [x] Barrier removal when a dependency becomes phase-local.
- [x] Naive-vs-fused equivalence tests.
- [x] Fusion report: groups, rejected pairs, reasons.

**Acceptance**

- [x] Fused super-program matches naive program on the corpus.
- [x] A `linear + bias + gelu` pattern fuses into one group.
- [x] An incompatible reduction pair is rejected with a recorded reason.
- [x] Fusion never produces a tile-size-dependent decision.
- [x] The pass is deterministic and idempotent on a fixed input.

**Depends on:** M7.  
**Track:** T3, T4.

---

### M9 — Fission and workspace materialization

**Goal:** Split the super-program into final kernels, correctly and without scheduling decisions.

**Deliverables**

- [ ] Split at remaining barriers, resource limits, layout conflicts, and `Repeat` boundaries.
- [ ] Live-in/live-out analysis.
- [ ] Materialize-vs-recompute decision.
- [ ] Workspace allocation, shape/dtype/alignment, lifetime, reuse, aliasing checks.
- [ ] Multi-output kernel support.
- [ ] `Kernel` records with bindings and structural keys.
- [ ] Fission equivalence test against the super-program interpreter.

**Acceptance**

- [ ] Fissioned execution matches the super-program within tolerance on the corpus.
- [ ] Every cross-kernel value has a workspace or a proven recomputation.
- [ ] Workspace reuse is justified by non-overlapping liveness.
- [ ] No tile/warp/autotune decision exists in the fission output.
- [ ] A program with a `Repeat` containing a barrier becomes an ordered sequence of launches.

**Depends on:** M8.  
**Track:** T3, T5.

---

### M10 — Block IR for elementwise and reduction kernels

**Goal:** Schedule the first kernel classes without Triton syntax.

**Deliverables**

- [ ] `Target` record and a CUDA target instance.
- [ ] Block IR types: grid, tile, threads/warps, shared memory, staging, mask, vector width,
      reduction strategy, layout.
- [ ] Scheduling for pointwise, reduction, and fused pointwise-reduction kernels.
- [ ] Mask elision driven by `ShapeEnv` proofs.
- [ ] Config enumeration for tile/warp/stages/vector width.
- [ ] Block IR printer and verifier (no `tl.*`, consistent reduction scope).
- [ ] Tests: schedule invariants, mask decisions, symbolic extent handling.

**Acceptance**

- [ ] A pointwise kernel and a two-phase reduction kernel schedule correctly for static shapes.
- [ ] The same schedules accept symbolic extents and emit masks when required.
- [ ] A proven-divisible extent emits no mask.
- [ ] Block IR has no Triton import.
- [ ] Configs are data, not hard-coded in the scheduler.

**Depends on:** M9.  
**Track:** T6 (Block IR).

---

### M11 — Triton Blocked IR, codegen, and minimal wrapper

**Goal:** Emit and run the first real Triton kernels.

**Deliverables**

- [ ] Triton Blocked IR types for program ids, arange, load/store, dot, reductions, where, casts,
      static/range loops, masks, layouts.
- [ ] Block IR → Triton Blocked IR lowering for pointwise and reduction kernels.
- [ ] Triton Blocked IR → Python source codegen.
- [ ] Kernel manifest: args, constexprs, grid, workspaces, shape params.
- [ ] Lazy Triton compilation with cache and clear failure reporting.
- [ ] Minimal wrapper: bind inputs/constants, allocate outputs/workspaces, launch, return.
- [ ] Shape-class check in the wrapper (not deleted).
- [ ] First end-to-end op-corpus run (user-run GPU).

**Acceptance**

- [ ] Generated Triton source is deterministic and readable.
- [ ] Pointwise and reduction kernels match Tensor IR reference within tolerance on GPU.
- [ ] The wrapper returns the expected output structure and does not silently accept an
      out-of-class shape.
- [ ] A compile failure prints the kernel name and Triton Blocked IR dump.
- [ ] No raw eager tensor crosses into an IR op.

**Depends on:** M10.  
**Track:** T6, T7 (codegen/runtime).

---

### M12 — First BERT end-to-end (static shapes)

**Goal:** Compile and run a BERT-family encoder with gBite kernels, static shapes.

**Deliverables**

- [ ] Matmul/linear Block IR and Triton lowering (`tl.dot`, layouts, K loop, epilogue fusion).
- [ ] Embedding gather, layer norm, softmax, residual, and activation paths.
- [ ] Full encoder block lowered, fused, fissioned, scheduled, and codegen'd.
- [ ] Wrapper runs the model.
- [ ] Accuracy check vs eager on the fixture (user-run).
- [ ] Kernel count and per-kernel timing report.
- [ ] Fallback report is empty for the supported fixture (or explicitly enumerated).

**Acceptance**

- [ ] `torch.compile(model, backend=bite_compile)` returns gBite kernels, not `gm`.
- [ ] Model output matches eager within dtype-appropriate tolerance.
- [ ] The benchmark harness has a `gbite` backend entry.
- [ ] No silent eager fallback in the measured path.
- [ ] The user-run command and result are recorded in the milestone log.

**Depends on:** M11, M5.  
**Track:** T6, T7, T8 (validation).

---

### M13 — Dynamic shapes and bucket dispatch

**Goal:** Avoid per-shape recompilation within a shape class.

**Deliverables**

- [ ] Symbolic extents carried through Tensor → Loop → Block → Triton IR.
- [ ] Runtime shape parameters in kernels and manifests.
- [ ] Masking/boundary handling for non-divisible extents.
- [ ] Bucket classification and wrapper dispatch.
- [ ] Minimum guard set derived from constraints.
- [ ] Recompile-count test over a sequence-length sweep.
- [ ] Cache keyed by shape class.

**Acceptance**

- [ ] One compiled program handles a range of sequence lengths within its class.
- [ ] Recompile count is zero within the range (or bounded and documented).
- [ ] Masked correctness holds at non-divisible extents.
- [ ] An out-of-class shape is rejected or dispatched to a different compiled program, never
      silently mis-read.
- [ ] User-run sweep results are recorded.

**Depends on:** M12.  
**Track:** T4, T6, T7.

---

### M14 — Autotuning and persistent cache

**Goal:** Select good configs per final kernel and reuse them.

**Deliverables**

- [ ] Config space and legality filters per kernel class.
- [ ] Bounded autotune over configs per shape class.
- [ ] Persistent content-addressed cache keyed by structural kernel + target + shape class +
      config + compiler version.
- [ ] Cold/warm benchmark reporting.
- [ ] Heuristic fallback when autotuning is disabled.
- [ ] Cache-hit path with no recompilation.

**Acceptance**

- [ ] Autotuned config beats or matches the heuristic default on the benchmark corpus (user-run).
- [ ] A warm run performs zero compiles.
- [ ] Changing only a runtime shape inside the class does not invalidate the cache.
- [ ] Cache corruption or version mismatch fails safely and recompiles.
- [ ] Results are reported separately for compile time and run time.

**Depends on:** M13.  
**Track:** T6, T7, T8.

---

### M15 — Hardening, docs, and regression suite

**Goal:** Make the first stage maintainable and honest.

**Deliverables**

- [ ] Remove scaffolding: no `return gm` default, no compile-path prints, no dead IR stubs.
- [ ] Full op-corpus regression suite with L0–L3 layers.
- [ ] BERT fixture plus at least one non-BERT transformer block.
- [ ] Compiler diagnostics: graph dump, phase dump, fission report, Triton IR dump.
- [ ] Design docs updated with actual interfaces and deviations.
- [ ] Performance report with methodology and caveats.
- [ ] Known-limitations section maintained.

**Acceptance**

- [ ] CI/user-run suite passes on the supported corpus.
- [ ] No known silent correctness hazard remains undocumented.
- [ ] Every milestone checkbox has evidence.
- [ ] The document matches the code.

**Depends on:** M12–M14.  
**Track:** all.

---

## 9. Workload division

The work is split into eight tracks. A track owns a set of files and an interface; it does not own
the whole pipeline. Tracks run in parallel only after their interface is frozen.

### 9.1 Track summary

| Track | Name | Owns | Primary milestones | Can start after |
|---|---|---|---|---|
| T1 | IR core | graph, values, Tensor IR, Loop IR types, verifiers | M1, M3, M6 | M0 |
| T2 | Frontend | Dynamo/AOTAutograd, lowering registry, op routing, fallback | M2 | M1 interface |
| T3 | Middle-end | decomposition, loop formation, fusion, fission | M4, M7–M9 | M1, M3 interfaces |
| T4 | Shape analysis | `ShapeEnv`, symbolic dims, constraints, proofs, buckets | M5, parts of M8/M10/M13 | M3 interface |
| T5 | Reference execution | Tensor IR interpreter, Loop IR interpreter, parity tools | M3, M6, M9 acceptance | T1 types |
| T6 | Scheduling / codegen | Block IR, Triton Blocked IR, code generation, autotune | M10, M11, M14 | M9 interface |
| T7 | Runtime / wrapper | binding, allocation, launches, cache, fallback boundary | M11, M12, M13 | M11 manifest |
| T8 | Validation / benchmark | op corpus, BERT fixture, L0–L3 harness, perf methodology | M12, M14, M15 | M3, M6, M11 |

The numbering is not a priority order. It reflects ownership boundaries.

### 9.2 T1 — IR core

**Responsibilities**

- `Graph`, `Node`, `Value`, `Meta`, `Layout`.
- Tensor IR op base class, `infer_output_meta`, `structural_attrs`.
- Loop IR program/phase/barrier/loop types and verifier.
- Stability and serialization of IR for caching and debugging.
- No semantic pass lives here.

**Interfaces owned**

- `Graph.add_node`, value identity, `verify`, `structural_key`.
- `infer_output_meta` contract.
- Loop IR verifier contract.

**Definition of done**

- Graph can represent the BERT encoder without mixed values.
- Verify catches the listed structural errors.
- Loop IR verifier catches barrier/liveness violations.

**Parallel work**

- Can start immediately on M1.
- Tensor IR op family and Loop IR types can be built in parallel after `Value`/`Meta` are frozen.

---

### 9.3 T2 — Frontend

**Responsibilities**

- `torch.compile` / `aot_autograd` entry point.
- FX interpreter as dispatcher.
- Lowering registry and op-route table.
- Placeholder/constant binding.
- Strict mode and explicit fallback subgraph.
- Diagnostic dumps.

**Interfaces owned**

- `bite_compile` behavior and options.
- `LoweringResult` / value-producing lowering contract.
- `FallbackNode` contract.

**Definition of done**

- BERT encoder graph lowers with no mixed values.
- Unsupported ops fail at the right node or fall back explicitly.
- No compile-path prints.
- Diagnostic mode still returns runnable `gm`.

**Parallel work**

- Can start on known defects immediately, but the value-producing interface depends on M1.
- Fallback design can proceed in parallel with M1; implementation depends on the graph.

---

### 9.4 T3 — Middle-end

**Responsibilities**

- Compute IR decomposition rules.
- Tensor IR → Loop IR phase lowering.
- Phase dependency graph and conservative barrier insertion.
- Fusion partitioner and legality gates.
- Loop-level rewrites.
- Fission, liveness, materialization, workspaces.

**Interfaces owned**

- `decompose()` dispatch and rule order.
- `Phase` lowering for each primitive.
- `FusionPlan` / `KernelPartition`.
- `FissionResult` / `Kernel` records.

**Definition of done**

- One phase per op baseline is correct.
- Fusion reduces group count legally.
- Fissioned kernels match the super-program.
- No tile decisions in output.

**Parallel work**

- Decomposition (M4) can start after Tensor IR contract, in parallel with M5/M6.
- Phase lowering (M7) depends on Loop IR types (M6).
- Liveness/workspace tooling can start once Loop IR buffers are defined.

---

### 9.5 T4 — Shape analysis

**Responsibilities**

- `ShapeEnv` and symbolic expressions.
- Frontend bridge from PyTorch symbols.
- Constraint collection and proof queries.
- Bucket classification and minimum guard set.
- Shape facts consumed by all tracks.

**Interfaces owned**

- `Dim`/`ShapeExpr`/`Constraint` types.
- `prove`, `is_divisible`, `bound`, `simplify`, `classify`.
- Shape-class descriptor used in cache keys and wrapper dispatch.

**Definition of done**

- Symbolic shapes survive Tensor → Loop → Block.
- Masks are emitted only when needed.
- Bucket classification is deterministic.
- Unsupported expressions fail explicitly.

**Parallel work**

- Can start after `Meta` shape representation is frozen (M1).
- Constraint collection is incremental; it does not block M1–M4 as long as concrete shapes work.

---

### 9.6 T5 — Reference execution

**Responsibilities**

- Tensor IR interpreter.
- Loop IR phase interpreter.
- Fission equivalence runner.
- Comparison utilities, tolerances, per-node dumps.
- Test corpus generation for L0–L3.

**Interfaces owned**

- `run_tensor_ir(graph, inputs)`.
- `run_loop_ir(program, buffers)`.
- `compare(expected, actual, dtype, rtol, atol)`.

**Definition of done**

- L0–L3 harness works on the corpus.
- A failing stage identifies the responsible layer.
- Random ops are seeded and deterministic.

**Parallel work**

- Tensor interpreter starts with M3.
- Loop interpreter starts with M6.
- Fission runner starts with M9.

---

### 9.7 T6 — Scheduling and codegen

**Responsibilities**

- Target description.
- Block IR types, scheduling, config enumeration.
- Triton Blocked IR and lowering.
- Triton Python codegen.
- Autotuning and config cache.

**Interfaces owned**

- `Target`.
- `BlockPlan` / Block IR.
- `TritonProgram` / codegen manifest.
- `Config` and autotune cache key.

**Definition of done**

- Pointwise and reduction kernels run correctly.
- Matmul/linear runs correctly.
- Configs are data; codegen is deterministic.
- Autotuning is optional and per final kernel.

**Parallel work**

- Target/Block IR design can start after M9 interface is agreed, even before M9 is implemented.
- Triton Blocked IR and codegen can start against a hand-written Block IR fixture.
- Autotune infrastructure can start after the codegen manifest is frozen.

---

### 9.8 T7 — Runtime and wrapper

**Responsibilities**

- Compiled callable, parameter binding, buffer allocation.
- Shape-class validation and dispatch.
- Kernel launch order and workspace reuse.
- Lazy Triton compilation and persistent cache.
- Fallback execution boundary.

**Interfaces owned**

- `CompiledModel.__call__`.
- Manifest schema consumed by the wrapper.
- Cache directory layout and invalidation.

**Definition of done**

- `bite_compile` returns a real callable.
- Outputs match eager on the fixture.
- Out-of-class shapes are handled safely.
- Warm runs do not recompile.

**Parallel work**

- Manifest schema can be designed with T6 during M10.
- Allocation/binding logic can be built against a fake manifest before codegen exists.
- Do not start final integration before M11 manifest freeze.

---

### 9.9 T8 — Validation and benchmark

**Responsibilities**

- Op corpus and BERT fixture.
- L0–L3 correctness runs.
- Benchmark harness integration (`eager`, `inductor`, `gbite`).
- Fairness methodology, reporting, caveats.
- User-run command preparation and result capture.

**Interfaces owned**

- Test fixtures and expected outputs.
- Benchmark config and report schema.
- "Not run" / "stale" reporting.

**Definition of done**

- Every milestone has runnable acceptance commands.
- Results are reported with environment and methodology.
- No performance claim lacks a matching correctness check.

**Parallel work**

- Corpus can be built from M3 onward.
- Benchmark integration can be prepared before gBite kernels exist, but its `gbite` entry stays
  disabled until M12.

---

### 9.10 Milestone ownership matrix

| Milestone | Lead | Supporting | Review |
|---|---|---|---|
| M1 Graph/value | T1 | T2, T5 | T3 |
| M2 Frontend | T2 | T1, T4 | T8 |
| M3 Tensor IR + ref | T1 | T5, T8 | T3 |
| M4 Compute/decomp | T3 | T1, T5 | T4 |
| M5 ShapeEnv | T4 | T1, T2 | T3 |
| M6 Loop IR core | T1 | T5, T3 | T4 |
| M7 Phase lowering | T3 | T1, T5 | T4 |
| M8 Fusion | T3 | T4, T5 | T6 |
| M9 Fission | T3 | T5, T6 | T4 |
| M10 Block IR | T6 | T4, T3 | T7 |
| M11 Triton IR/codegen | T6 | T7, T5 | T1 |
| M12 BERT e2e | T6 | T7, T8, T3 | all |
| M13 Dynamic shapes | T4 | T6, T7 | T8 |
| M14 Autotune/cache | T6 | T7, T8 | T4 |
| M15 Hardening | all | all | all |

A "lead" owns the deliverable and the interface. Supporting tracks may land code in their own
files, but interface changes require the lead's review and an update to this document.

### 9.11 Critical path

```text
M1 Graph/value
  ├─ M2 Frontend ───────────────┐
  ├─ M3 Tensor IR + ref ── M4 Decomp
  │        │                    │
  │        └─ M5 ShapeEnv ──────┤
  │                             ▼
  └───────────────────────── M6 Loop IR core
                                │
                                ▼
                           M7 Phase lowering
                                │
                                ▼
                           M8 Fusion
                                │
                                ▼
                           M9 Fission
                                │
                                ▼
                           M10 Block IR
                                │
                                ▼
                     M11 Triton IR + wrapper
                                │
                                ▼
                         M12 BERT end-to-end
                          │            │
                          ▼            ▼
                    M13 Dynamic     M14 Autotune
                          └─────┬──────┘
                                ▼
                            M15 Hardening
```

The critical path is **M1 → M3 → M6 → M7 → M8 → M9 → M10 → M11 → M12**. M2, M4, M5, and T5/T8 work
parallelize around it. Do not start M10 implementation before the M9 `Kernel` interface is frozen,
or you will rewrite the scheduler twice.

### 9.12 Parallelization plan

**Wave 1 (after M0)**

- T1: M1 graph/value.
- T2: fix known lowering defects against the existing flat representation (temporary, throwaway
  where the interface changes).
- T4: design `ShapeEnv` types and frontend bridge.
- T8: build the op corpus and user-run command templates.

**Wave 2 (after M1 interface freeze)**

- T1: Tensor IR metadata and Loop IR types.
- T2: value-producing frontend + routing/fallback.
- T3: decomposition rules against the new graph.
- T5: Tensor IR interpreter.
- T4: constraint collection.

**Wave 3 (after M6 interface freeze)**

- T3: phase lowering + fusion.
- T4: shape facts for fusion/reduction.
- T5: Loop IR interpreter and parity harness.
- T6: target/Block IR design against fixtures.

**Wave 4 (after M9 interface freeze)**

- T3: fission hardening.
- T6: Block IR + Triton IR + codegen.
- T7: manifest, wrapper, cache.
- T8: correctness corpus expansion.

**Wave 5 (after M11)**

- T6/T7: BERT integration.
- T4/T6/T7: dynamic shapes.
- T6/T7/T8: autotune and perf.
- All: hardening.

### 9.13 Interface freeze points

An interface is frozen when its types and invariants are written in this document and at least one
consumer and one producer compile against it. Changes after freeze require a note in Section 11
(Decision log) and a migration of all consumers.

| Freeze | Interface | Frozen at | Consumers |
|---|---|---|---|
| F1 | `Value`/`Meta`/`Graph` and `infer_output_meta` | end of M1 | all tracks |
| F2 | `LoweringResult` and fallback node | end of M2 | T1, T3, T7 |
| F3 | `Dim`/`ShapeExpr`/`Constraint`/`classify` | end of M5 | T1, T3, T6, T7 |
| F4 | `Program`/`Phase`/`Barrier`/`Reduce` verifier | end of M6 | T3, T5, T6 |
| F5 | `Kernel`/workspace metadata from fission | end of M9 | T6, T7, T8 |
| F6 | Triton codegen manifest | end of M11 | T7, T8 |
| F7 | Cache key and report schema | end of M14 | T7, T8 |

### 9.14 Coordination rules

1. A track may not change another track's frozen interface without a decision-log entry.
2. Every pass lands with a reference test and a naive-vs-optimized comparison where applicable.
3. Every performance claim lands with the command, environment, and a correctness check.
4. No track may add a dependency or install anything. Dependency requests go to the user.
5. No track may put tile/autotune decisions before fission.
6. Debug output is opt-in and never the primary compile path.
7. If a milestone's acceptance cannot be run by the agent, the milestone stays `[~]` or `[!]` until
   the user runs it and the result is recorded.

### 9.15 Relative effort and assignment template

Effort is relative, not a promise. It assumes one experienced compiler engineer and no environment
surprises. The critical path is longer than `total effort / headcount` because of interface freezes.

| Milestone | Size | Rough engineer-weeks | Main track | Parallelizable with |
|---|---|---|---|---|
| M1 Graph/value | L | 1–2 | T1 | M2 defect fixes, T8 corpus |
| M2 Frontend | M | 1 | T2 | M5 design |
| M3 Tensor IR + ref | L | 2 | T1/T5 | M2, M5 |
| M4 Compute/decomp | M | 1–2 | T3 | M5, M6 |
| M5 ShapeEnv | L | 2–3 | T4 | M6 |
| M6 Loop IR core | L | 2–3 | T1/T5 | M4, M5 |
| M7 Phase lowering | L | 2 | T3 | M5 |
| M8 Fusion | XL | 3–4 | T3 | M9 liveness tooling |
| M9 Fission | XL | 3–4 | T3 | M10 design |
| M10 Block IR | XL | 3–4 | T6 | M9 hardening |
| M11 Triton IR/codegen | XL | 3–5 | T6/T7 | M7 fixture kernels |
| M12 BERT e2e | XL | 4–6 | T6/T7 | M13 design |
| M13 Dynamic shapes | L | 3–4 | T4/T6 | M14 cache |
| M14 Autotune/cache | L | 2–3 | T6/T7 | M13 |
| M15 Hardening | L | 2–3 | all | — |

Total is roughly 34–48 engineer-weeks. With 2 engineers working in parallel after M1, expect
roughly 18–26 calendar weeks; with 3–4, roughly 12–18, bounded by the critical path. These ranges
are planning aids only.

**Assignment template**

| Track | Owner | Backup | Start milestone | Notes |
|---|---|---|---|---|
| T1 IR core | `<name>` | `<name>` | M1 | owns graph and IR invariants |
| T2 Frontend | `<name>` | `<name>` | M1/M2 | owns op routing and fallback |
| T3 Middle-end | `<name>` | `<name>` | M4 | owns fusion/fission correctness |
| T4 Shape analysis | `<name>` | `<name>` | M5 | owns symbolic representation |
| T5 Reference execution | `<name>` | `<name>` | M3 | owns triage harness |
| T6 Scheduling/codegen | `<name>` | `<name>` | M6/M10 | owns Block/Triton IR |
| T7 Runtime/wrapper | `<name>` | `<name>` | M11 | owns launch/cache/binding |
| T8 Validation/benchmark | `<name>` | `<name>` | M2 | owns evidence and reporting |

If the team is smaller than eight, one person owns multiple tracks; do not merge T1 with T3 or T5
with T6 during the first stage, because those pairs need independent review.

---

## 10. Test and benchmark protocol

### 10.1 Who runs what

| Action | Agent | User |
|---|---|---|
| Read code, write code, static analysis | yes | — |
| `python -c "import ..."` with no side effects | only if it cannot install/download/mutate | — |
| `pytest` or any test suite | **only with explicit approval for the exact command** | **yes** |
| Model tests, GPU tests, Triton compilation | **no** | **yes** |
| Benchmarks | **no** | **yes** |
| Installing PyTorch, Triton, CUDA, nvcc, model packages | **never** | **yes** |
| Downloading model weights | **no** unless explicitly approved | **yes** |

The agent prepares exact commands. The user runs them. Results are pasted back and recorded in the
progress log. If a command was not run, the document says "not run".

**Hard rule:** the agent must not run `pytest`, a model test, a GPU test, or a benchmark unless the
user explicitly authorizes that exact command. "The environment probably has the deps" is not
authorization.

### 10.2 Correctness layers

Run in this order. Do not skip a layer because a later layer passes.

**L0 — Tensor IR reference vs eager**

```bash
python -m pytest tests/test_tensor_ir_reference.py -q
```

Checks: frontend lowering, shape/dtype inference, decomposition, reference `forward`.

**L1 — Loop IR interpreter vs Tensor IR reference**

```bash
python -m pytest tests/test_loop_ir_interpreter.py -q
```

Checks: phase formation, barrier placement, loop bounds, per-op lowering.

**L2 — Fissioned kernels vs super-program**

```bash
python -m pytest tests/test_fission_equivalence.py -q
```

Checks: live-outs, workspaces, recompute decisions, multi-output kernels.

**L3 — Triton vs Loop IR reference**

```bash
python -m pytest tests/test_triton_parity.py -q
```

Checks: Block IR, Triton Blocked IR, codegen, wrapper. GPU required.

**Model-level**

```bash
python examples/models/BERT/bert.py
```

or the fixture's test file. Checks: full model output vs eager, fallback count, kernel count.

These commands are examples. The actual test names are created as the milestones land; this
document must be updated when they change.

### 10.3 Tolerances

| dtype | rtol | atol | Notes |
|---|---|---|---|
| fp32 | 1e-5 | 1e-6 | reductions may need 1e-4 |
| fp16 | 1e-2 | 1e-3 | accumulate in fp32 where possible |
| bf16 | 2e-2 | 1e-2 | looser due to mantissa |
| int | exact | exact | — |

- Logits and softmax uses the model-level tolerance plus a max-abs check.
- Any reduction reordering must be documented; bit-exact mode is a later feature.
- NaN/Inf behavior must match: a correct tolerance on finite values is not enough.

### 10.4 Benchmark methodology

**Fairness rules**

1. Same model, same weights, same dtype, same `torch.no_grad()`.
2. Same batch/sequence-length sweep for every backend.
3. Same device and driver; record GPU name and memory.
4. Warmup before measurement (default: 5 iterations for kernel timing, 10 for e2e).
5. Measure with CUDA events, not wall-clock, for kernel timing. E2E wall-clock is reported
   separately.
6. Report median and p95 across repeated runs; do not report a single best iteration.
7. Count compilation time separately from run time. Cold compile and warm run are different
   numbers.
8. Report kernel launches per call and fallback count.
9. Run an accuracy check in the same session as the performance run.
10. Record `git rev-parse HEAD`, `torch.__version__`, `triton.__version__`, CUDA driver version,
    GPU name, and cache state (cold/warm).
11. Do not compare a `gbite` run that silently falls back to eager against an Inductor run. Either
    eliminate the fallback or label the number as "with fallback".
12. Do not claim a speedup from compile-time caching while comparing against an uncached baseline.

**Backends**

| Key | Meaning |
|---|---|
| `eager` | PyTorch eager, no `torch.compile` |
| `inductor` | `torch.compile(..., backend="inductor")` |
| `inductor-reduce-overhead` | Inductor mode `reduce-overhead` |
| `inductor-max-autotune` | Inductor mode `max-autotune` |
| `gbite` | `torch.compile(..., backend=bite_compile)` |
| `gbite-kernel-only` | gBite kernels launched directly, without Dynamo overhead (later) |

Emmy is recorded as an external reference when available. It is not the direct baseline for a
`torch.compile` backend.

**Metrics**

- e2e latency (median, p95);
- kernel-only latency (median, p95);
- compile time (cold, warm);
- number of kernel launches;
- peak GPU memory;
- fallback count;
- numerical max error vs eager.

**Existing harness**

`benchmark/` already measures `eager` and Inductor modes. Integration work:

- [ ] Add a `gbite` backend entry to `benchmark/utils/bench_models.py`'s backend map.
- [ ] Add a config switch for compile mode and cache state.
- [ ] Record fallback count and kernel launches.
- [ ] Keep the existing `eager`/`inductor` results comparable.
- [ ] Do not enable `gbite` in the default config until M12.

### 10.5 Benchmark reporting template

```text
Model:            bert-base-uncased
Task:             encoder forward, inference
dtype:            fp32
Batch x Seq:      1x128, 1x256, 8x128, 8x512
GPU:              <user fills>
Driver / CUDA:    <user fills>
torch / triton:   <user fills>
Commit:           <git sha>
Cache:            cold compile + warm run

Backend            e2e median  e2e p95  kernel median  launches  fallback  max err
eager              ...
inductor           ...
gbite              ...

Compile time:      gBite <x> s cold, <y> s warm
Notes:             ...
```

### 10.6 Failure reporting

When a user-run test fails, record:

- exact command;
- full traceback (trimmed only for unrelated frames);
- stage (L0/L1/L2/L3/model);
- graph/phase/kernel dump if available;
- whether the failure is environment (missing dep, no GPU) or compiler;
- the smallest reproducer.

Do not "fix" an environment failure by installing something. Report it and ask the user.

---

## 11. Decision and deviation log

Every change to a frozen interface, a milestone order, or a design decision in Section 6 gets an
entry here. The log is append-only.

| Date | Decision / deviation | Reason | Affected milestones | Approved by |
|---|---|---|---|---|
| 2026-11-04 | Initial plan consolidated | Align implementation with agreed architecture | all | user + agent |

### 11.1 How to add an entry

1. Add a row with the date and a one-line summary.
2. Add a short subsection if the change is not obvious:

```markdown
#### YYYY-MM-DD — <title>

**Previous:** ...
**New:** ...
**Why:** ...
**Migration:** ...
**Milestones affected:** ...
```

3. Update the affected section in place so the document has one truth, not a chain of contradictions.

### 11.2 Decisions explicitly not open for silent reversal

- The super-program is imperative, not a DAG of loop nests (D4).
- Fission is before block scheduling and autotuning (D6).
- No barrier inside a device loop (D8).
- Shape is symbolic from Tensor IR onward (D9).
- "No guards" means shape-class dispatch, not deleted correctness checks (D10).
- Reference execution precedes Triton debugging (D11).
- No mixed IR/eager values (D12).
- No dependency installation by the agent (Section 0).

---

## 12. Proposed file layout

This is the target layout. Existing files are migrated incrementally; do not delete user work to
match it. The rule is one dialect and one pass family per module, with interfaces matching the
frozen contracts.

```text
gBite/
├── __init__.py                  # bite_compile, diagnostics options, public entry
├── options.py                   # compiler options, strict/fallback, diagnostics
├── pipeline.py                  # stage orchestration; no pass logic
│
├── frontend/
│   ├── dynamo.py                # torch.compile / aot_autograd entry
│   ├── fx_lowering.py           # fx.Interpreter -> Graph (was graph.py)
│   ├── lowering.py              # aten -> Compute/Tensor op registry
│   ├── routing.py               # compute/tensor/layout/constant/fallback/reject table
│   ├── fallback.py              # explicit fallback subgraph node + runner
│   └── debug.py                 # opt-in dumps; no compile-path prints
│
├── graph/
│   ├── graph.py                 # Graph, Node, Value, Meta, Layout
│   ├── verify.py                # structural verifier
│   ├── key.py                   # structural_key / hashing
│   └── shape_graph.py           # existing; folded into ShapeEnv bridge or removed
│
├── shape/
│   ├── dim.py                   # Dim, SymDim, ShapeExpr
│   ├── env.py                   # ShapeEnv, constraints, proofs
│   ├── frontend_bridge.py       # PyTorch SymInt/ShapeEnv adapter
│   ├── constraints.py           # equality/divisibility/bounds/alignment
│   └── bucket.py                # shape class + classify
│
├── ir/
│   ├── graph.py                 # optional re-export of graph/ for compatibility
│   ├── tensor/
│   │   ├── ops.py               # Tensor IR op classes
│   │   ├── infer.py             # shape/dtype/broadcast/promotion
│   │   ├── interpreter.py       # reference executor
│   │   └── __init__.py
│   ├── compute/
│   │   ├── ops.py               # Linear, Matmul, Softmax, LayerNorm, Embedding
│   │   ├── decompose.py         # semantic -> tensor primitives
│   │   └── __init__.py
│   ├── loop/
│   │   ├── program.py           # Program, Phase, Barrier, buffers
│   │   ├── ops.py               # Parallel/Serial/Reduce/Load/Store/If/Repeat
│   │   ├── lower.py             # Tensor IR -> per-op phases
│   │   ├── fuse.py              # phase dependency graph + fusion partition
│   │   ├── fission.py           # split + liveness + workspaces
│   │   ├── interpreter.py       # phase interpreter
│   │   ├── verify.py            # barrier/liveness/type checks
│   │   └── __init__.py
│   ├── block/
│   │   ├── target.py            # Target record, CUDA target
│   │   ├── schedule.py          # Block IR construction
│   │   ├── config.py            # legal config enumeration
│   │   ├── verify.py            # no tl.*, schedule invariants
│   │   └── __init__.py
│   └── triton/
│       ├── program.py           # Triton Blocked IR
│       ├── lower.py             # Block IR -> Triton Blocked IR
│       ├── codegen.py           # Triton Blocked IR -> Python source
│       ├── autotune.py          # config search + selection
│       ├── cache.py             # kernel/config cache keys
│       └── __init__.py
│
├── runtime/
│   ├── binding.py               # params/constants -> kernel args
│   ├── allocate.py              # outputs + workspaces, reuse
│   ├── launch.py                # ordered kernel launches
│   ├── wrapper.py               # CompiledModel.__call__, shape class check
│   ├── fallback.py              # subgraph execution
│   └── cache.py                 # persistent plan/code cache
│
└── tests/                       # or top-level tests/; one location, not both
    ├── test_graph.py
    ├── test_frontend_routing.py
    ├── test_tensor_ir_reference.py
    ├── test_compute_decomposition.py
    ├── test_shape_env.py
    ├── test_loop_ir_interpreter.py
    ├── test_fusion_equivalence.py
    ├── test_fission_equivalence.py
    ├── test_block_ir.py
    ├── test_triton_parity.py
    └── fixtures/
        ├── op_corpus.py
        └── bert_encoder.py
```

Notes:

- `gBite/ir/expr.py`, `stmt.py`, `func.py`, and `module.py` are current stubs. Either migrate them
  into `ir/loop/` or remove them when their replacements land. Do not leave two Loop IRs.
- `gBite/graph/shape_graph.py` currently has no implementation. It becomes `shape/` or is removed.
- `gBite/frontend/graph.py` remains the FX interpreter but is renamed only if it does not disrupt
  in-flight user changes.
- Tests must live in one place. The current top-level `tests/` is fine; the proposal above is
  illustrative, not a requirement to duplicate.
- Generated artifacts, caches, and Triton sources go under a git-ignored build/cache directory.

---

## 13. Immediate next actions

These are the first implementation steps after this document. They are ordered so each step has a
runnable acceptance test and does not depend on GPU execution.

### Step 1 — Freeze the graph/value interface (M1)

- Write `Graph`, `Node`, `Value`, `Meta`, `Layout`.
- Implement `add_input`, `add_constant`, `add_node`, `verify`.
- Add a hand-built `add -> mul` test.
- Do not change FX lowering yet beyond returning values.

**Exit:** graph tests pass; the interface is frozen for T1–T5.

### Step 2 — Route frontend values through the graph (M1/M2)

- `placeholder` → graph input.
- `get_attr` → constant/parameter node.
- `call_function` → lowering returns values.
- Fix the known lowering defects.
- Add strict error and explicit fallback node.
- Remove compile-path prints.

**Exit:** a small two-op graph lowers with correct producers and no mixed values.

### Step 3 — Tensor IR metadata and interpreter (M3)

- Add `infer_output_meta` and `forward` for the op corpus.
- Add shared broadcast/promotion helpers.
- Add `TensorInterpreter`.
- Compare against eager on CPU.

**Exit:** L0 passes for the corpus.

### Step 4 — Compute IR decomposition (M4)

- Implement stable softmax, layer norm, linear+bias, embedding, matmul.
- Add decomposition pass and tests.

**Exit:** decomposed graph matches eager; decomposition is idempotent.

### Step 5 — ShapeEnv v1 (M5)

- Add `Dim`, `ShapeExpr`, `Constraint`, `ShapeEnv`.
- Bridge concrete and symbolic frontend shapes.
- Add proof queries used by later passes.

**Exit:** symbolic reshape/broadcast/divisibility tests pass.

### Step 6 — Loop IR core + interpreter (M6)

- Implement `Program`, `Phase`, `Barrier`, loops, reduce, load/store, alloc.
- Implement verifier and phase interpreter.
- Add hand-written two-phase reduction test.

**Exit:** L1 for the hand-written program; verifier rejects illegal barrier/liveness.

### Step 7 — Per-op phases + super-program (M7)

- Lower Tensor IR primitives to phases.
- Add conservative barrier insertion.
- Build the naive super-program.

**Exit:** naive super-program matches Tensor IR reference.

### Step 8 — Fusion + fission (M8/M9)

- Add pointwise/reduction/epilogue fusion with legality gates.
- Add liveness, workspaces, materialize-vs-recompute.
- Add equivalence tests.

**Exit:** L1 optimized and L2 fission pass.

### Step 9 — First Triton kernel (M10/M11)

- Add target and Block IR for pointwise + reduction.
- Add Triton Blocked IR and codegen.
- Add minimal wrapper and run on GPU (user-run).

**Exit:** L3 pointwise/reduction parity.

### Step 10 — BERT end-to-end (M12)

- Add matmul/linear scheduling and `tl.dot` lowering.
- Integrate the encoder block.
- Add `gbite` to the benchmark harness.

**Exit:** model parity and first honest benchmark.

### Step 11 — Dynamic shapes + autotune (M13/M14)

- Carry symbolic extents through Block/Triton IR.
- Add bucket dispatch and recompile-count test.
- Add bounded autotuning and persistent cache.

**Exit:** one compiled program for a shape class; warm runs do not compile.

### Step 12 — Hardening (M15)

- Remove scaffolding.
- Complete diagnostics and docs.
- Record methodology and known limitations.

---

## 14. Progress dashboard

This table is updated when a milestone changes state. The detailed checklists are in Section 8.

| Milestone | Status | Evidence / blocker | Last updated |
|---|---|---|---|
| M0 Baseline + plan | done | `PLAN.md` Sections 0–15 | 2026-11-04 |
| M1 Graph/value | done | `gBite/graph/` + `tests/test_graph.py`; user-run graph tests pass | 2026-11-04 |
| M2 Frontend hardening | done | `gBite/frontend/`; user-run frontend lowering/routing/fallback tests pass | 2026-11-05 |
| M3 Tensor IR + reference | done | `gBite/ir/tensor/`, `gBite/ir/compute/`, `gBite/ir/interpret/`; user-run M3 corpus and frontend tests pass | 2026-11-05 |
| M4 Compute/decomposition | done | `gBite/ir/compute/`, `gBite/passes/decompose.py`; user-run M4 corpus passes | 2026-11-06 |
| M5 ShapeEnv | done | `gBite/shape/` + `tests/test_shape_env.py`; user-run shape tests pass | 2026-11-06 |
| M6 Loop IR core | done | `gBite/ir/loop/`, `gBite/ir/interpret/loop.py` + `tests/test_loop_ir_interpreter.py`; user-run Loop IR tests pass | 2026-11-06 |
| M7 Phase lowering | done | `gBite/ir/loop/lower.py`, `gBite/passes/loop_form.py` + `tests/test_m7_loop_form.py`; user-run M7 corpus and full suite pass | 2026-11-06 |
| M8 Fusion | done | `gBite/passes/fusion.py` + `tests/test_m8_fusion.py`; user-run M8 corpus passes (200 passed, 1 fixed test-only failure) | 2026-11-06 |
| M9 Fission | not started | — | 2026-11-04 |
| M10 Block IR | not started | — | 2026-11-04 |
| M11 Triton IR/codegen | not started | — | 2026-11-04 |
| M12 BERT e2e | not started | — | 2026-11-04 |
| M13 Dynamic shapes | not started | — | 2026-11-04 |
| M14 Autotune/cache | not started | — | 2026-11-04 |
| M15 Hardening | not started | — | 2026-11-04 |

### 14.1 Milestone log

Append one entry per state change:

```markdown
#### YYYY-MM-DD — M<N> <state>

- Commit: <sha or "uncommitted">
- Commands run by: <agent/user>
- Evidence: <test output / report path>
- Notes: <deviations, blockers>
```

No entry means no claim.

#### 2026-11-04 — M1 in progress

- Commit: uncommitted
- Commands run by: agent (syntax parse only)
- Evidence: `gBite/graph/` added; `tests/test_graph.py` added; tests not run
- Notes: graph container and value model implemented. Frontend integration is still open and
  belongs with M2/M3 metadata work.

#### 2026-11-04 — M1 graph core done

- Commit: b96a700
- Commands run by: user
- Evidence: user-run pytest on `tests/test_graph.py` and `tests/test_fx_graph_lowering.py`: all pass
- Notes: graph container, debug serialization, and signature/dead-output verification are complete.
  `FxGraphLowering` integration moved to M2 because it depends on op routing and metadata work.

#### 2026-11-05 — M2 done

- Commit: ea76e6d (with 21ee2fe and 91c8ed3)
- Commands run by: user
- Evidence: user-run pytest on `tests/test_frontend_lowering.py`,
  `tests/test_frontend_routing.py`, and `tests/test_fx_graph_lowering.py`: all pass
- Notes: explicit route table replaces implicit registration; lowerings are pure constructors,
  strict/diagnostic/fallback modes are covered, and the compile path has no prints. The external
  `bert_pytorch` check remains opt-in; a local BERT-shaped fixture covers the default corpus.

#### 2026-11-05 — M3 done

- Commit: 096dd0b, d8f23e6, 62d3d62, bf3312c, 7fa03bd, 0742a40
- Commands run by: user
- Evidence: user-run pytest on `tests/test_tensor_ir_m3.py`, `tests/test_fx_graph_lowering.py`,
  `tests/test_frontend_lowering.py`, `tests/test_frontend_routing.py`, and `tests/test_graph.py`:
  all pass
- Notes: Tensor IR and Compute IR inference are total for the corpus and reject illegal broadcast,
  reshape, and matmul contraction during inference. The reference interpreter runs on PyTorch
  tensors, and the frontend validates inferred metadata against FX meta as a hint only.

#### 2026-11-06 — M4 done

- Commit: uncommitted
- Commands run by: user
- Evidence: user-run `tests/test_m4_decompose.py`: all pass
- Notes: decomposition rule table, stable softmax, layer norm, linear+bias, embedding, retained
  compute ops, and idempotence are covered against eager PyTorch. Layer-norm now applies the
  affine transform in the accumulation dtype and converts only the final output back to the
  input dtype.

#### 2026-11-06 — M5 done

- Commit: uncommitted
- Commands run by: user
- Evidence: user-run `tests/test_shape_env.py`: all pass
- Notes: `ShapeEnv`, symbolic inference, constraint collection, proof queries, minimum guard sets,
  bucket classification, and concrete specialization are implemented. Tensor IR inference records
  symbolic broadcast/reshape/contraction constraints when an optional `shape_env` is supplied.

#### 2026-11-06 — M6 done

- Commit: uncommitted
- Commands run by: user
- Evidence: user-run `tests/test_loop_ir_interpreter.py`: all pass
- Notes: Loop IR types, buffer roles, structural verifier, deterministic printer, and phase
  interpreter are implemented. Barriers split phases, phase-local values cannot cross a barrier,
  and `Repeat` with a barrier runs as a host-level loop.

#### 2026-11-06 — M7 done

- Commit: uncommitted
- Commands run by: user
- Evidence: user-run full suite (`186 passed`), including `tests/test_m7_loop_form.py`
- Notes: every Tensor IR primitive lowers to phases with all node outputs materialized as global
  buffers. Reductions use the canonical `:partial`/`:final` pair behind a barrier, barrier
  placement scans `reads | writes` conservatively (RAW/WAW/WAR), and optional `repeats` wrap a
  phase group in a program-level `Repeat`. A BERT-style encoder block assembles and verifies.

#### 2026-11-06 — M8 done

- Commit: uncommitted
- Commands run by: user
- Evidence: user-run `tests/test_m8_fusion.py`: all pass
- Notes: fusion is implemented as bottom-up producer inlining across barriers. Pointwise chains,
  broadcasts, layout maps, block-scoped contractions, matmul epilogues, and `:final` reduction
  phases inline into consumers; multi-consumer producers stay materialized (and independent
  siblings share a group), `:partial` reductions keep the canonical two-phase barrier, and
  dynamic gathers, opaque calls, layout conflicts, and live-range overflows are reported as
  rejections with explicit gates. Barriers are recomputed from a true RAW/WAW/WAR hazard scan,
  dead phases and unused workspaces are eliminated, duplicate local assignments are CSE'd, and
  `interchange_parallel_axes` exposes boolean loop interchange. The pass accepts a `ShapeEnv`
  and preserves symbolic dims; it never emits tile, warp, shared-memory, or autotune state.
  Materialize-vs-recompute is currently a recorded policy decision (materialize multi-consumer
  producers); the recompute alternative is deferred to M9's liveness and cost model.

---

## 15. Appendices

### 15.1 Initial supported op inventory (target)

This is the first-stage coverage target, not a promise for every overload. It is grouped by the
route in Section 5.3.

| Family | Ops | Route | First consumer |
|---|---|---|---|
| Elementwise binary | `add`, `sub`, `mul`, `div`, `pow`, `maximum`, `minimum` | tensor | BERT residual/attention |
| Elementwise unary | `neg`, `exp`, `log`, `sqrt`, `tanh`, `erf`, `gelu`, `silu`, `sigmoid`, `relu` | tensor | activations |
| Comparison/select | `eq`, `ne`, `lt`, `le`, `gt`, `ge`, `where` | tensor | masks/softmax |
| Cast | `_to_copy`, `to.dtype` | tensor | dtype boundaries |
| Reduction | `sum`, `mean`, `max`, `min`, `argmax` | tensor | softmax/layernorm |
| Layout | `view`, `reshape`, `flatten`, `squeeze`, `unsqueeze`, `transpose`, `permute`, `expand`, `slice`, `repeat` | layout | attention/MLP |
| Gather | `embedding`, `index_select`, `gather` | tensor | embeddings |
| Contraction | `mm`, `bmm`, `matmul`, `linear` | compute/tensor | QKV/MLP |
| Normalization | `softmax`, `layer_norm`, `batch_norm` (inference) | compute | attention/blocks |
| Construction | `zeros`, `ones`, `full`, `empty`, `arange` | tensor | masks/positions |
| Structural | `getitem`, `tuple`, `detach` | tensor | graph plumbing |

Explicitly deferred: `scatter`/`index_put` beyond what is needed, `conv`, `pool`, `rnn`, `lstm`,
`einsum` (unless decomposed to matmul), custom ops, quantized ops, sparse ops, `nonzero`,
data-dependent control flow.

### 15.2 Known defects mapped to milestones

| Defect | Location | Fixed in |
|---|---|---|
| `bite_compile` returns `gm` | `gBite/__init__.py` | M11/M12 (diagnostic mode until then) |
| `fw_compile` prints ops and returns `gm` | `gBite/frontend/dynamo.py` | M2 |
| Flat `operations` list | `gBite/frontend/graph.py` | M1/M2 |
| `placeholder` creates no input | `gBite/frontend/graph.py` | M2 |
| `get_attr` returns real parameter | `gBite/frontend/graph.py` | M2 |
| `call_method`/`call_module` are `pass` | `gBite/frontend/graph.py` | M2 |
| `where` drops condition | `gBite/frontend/lowering.py` | M2 |
| softmax/dropout wrong wrapper | `gBite/frontend/lowering.py` | M2 |
| dropout registered twice | `gBite/frontend/lowering.py` | M2 |
| reductions read missing dtype | `gBite/frontend/lowering.py` | M2/M3 |
| slice/embedding/repeat incomplete | `gBite/frontend/lowering.py` | M2/M3 |
| No shape inference | `gBite/ir/tensor/tensors.py` | M3 |
| No reference execution | all IR | M3/M6 |
| Compute/Tensor disconnected | `gBite/ir/compute/` | M4 |
| Loop IR stubs unused | `gBite/ir/expr.py` etc. | M6 |
| No fission/liveness | — | M9 |
| No Block IR | — | M10 |
| No Triton codegen/wrapper | — | M11 |
| No dynamic shapes | — | M5/M13 |
| No autotune/cache | — | M14 |
| Smoke test asserts nothing | `tests/test_fx_graph_lowering.py` | M12/M15 |
| Benchmark lacks `gbite` | `benchmark/utils/bench_models.py` | M12 |

### 15.3 Numerical and semantic notes

- Softmax must subtract the row max before `exp`; do not rely on tolerance to hide overflow.
- Layer norm computes mean/variance in the accumulation dtype, then applies affine in the output
  dtype. Match PyTorch's epsilon default unless the op records a different one.
- Mean over integers is not a valid first-stage case; reject or disallow.
- `view` is legal only when stride-compatible; otherwise use `reshape` semantics with a copy or
  fail. The first stage should prefer explicit materialization over silent wrong strides.
- `expand` with a zero-sized dimension is a legal PyTorch case but a masking hazard; test it.
- Matmul with `K == 0` and empty batches must not be special-cased incorrectly.
- Dropout in inference is identity; if a training-mode graph appears, reject it in the first stage.
- Batch norm in inference is an affine transform; do not lower it as training statistics.
- `embedding` with `padding_idx` has a gradient-only effect; in inference it is a plain gather
  unless `max_norm` is set. Record the exact semantics before lowering.
- Any op with a random result is non-deterministic and must be flagged in fusion/fission.

### 15.4 A short reading guide for new contributors

1. Read Section 0 first. It is not negotiable.
2. Read Section 2 for the pipeline and Section 5 for the contracts.
3. Read Section 6 for why the design is shaped this way.
4. Pick a milestone from Section 8 and its track from Section 9.
5. Run only the commands in Section 10 that you are allowed to run. Ask the user for the rest.
6. Record evidence in Section 14. A checked box without evidence is not done.

### 15.5 Status of this document

This document is intentionally detailed and intentionally incomplete. It will drift from the code;
the decision log and milestone log are how drift is managed. If a section contradicts the code and
the code is correct, update the section. If the code contradicts a frozen interface, stop and add a
decision-log entry before changing either.

---

## 16. Commit protocol

Code commits are part of the deliverable. Every commit must explain what changed, why, which
milestone it advances, and what was actually verified. `PLAN.md` itself is never committed
(Section 0, rule 7).

### 16.1 Message format

```text
<type>(<scope>): <imperative summary>

<why this change is needed>

Milestone: M<N>
Tests: <what ran, or "not run (user-run required)">
Commands:
  <exact commands run, or the commands the user must run>
```

**Types**

| Type | Use |
|---|---|
| `feat` | new compiler capability or IR construct |
| `fix` | correctness bug |
| `refactor` | internal restructuring with no behavior change |
| `test` | tests, fixtures, harness |
| `perf` | performance improvement with measurements |
| `docs` | documentation outside `PLAN.md` |
| `chore` | build, tooling, cleanup |

**Scopes** (examples): `frontend`, `ir`, `tensor-ir`, `compute-ir`, `loop-ir`, `shape`, `fusion`,
`fission`, `block-ir`, `triton`, `runtime`, `bench`, `tests`.

### 16.2 Rules

1. **One logical change per commit.** Do not mix a refactor with a behavior change.
2. **Do not commit generated artifacts.** No `build/`, `.pytest_cache/`, Triton caches, model
   weights, benchmark outputs, or `PLAN.md`.
3. **Do not commit unrelated user changes.** Stage explicit paths; never use `git add -A` or
   `git add .` while the tree contains work you do not own.
4. **State tests honestly.** If the agent did not run a test, write `Tests: not run` and list the
   exact user-run command. Do not imply verification that did not happen.
5. **Reference the milestone.** `Milestone: M3` makes history searchable by plan stage.
6. **Name the invariant.** If the commit changes a frozen interface, say which freeze (F1–F7) and
   link the decision-log entry.
7. **Do not amend, rebase, force-push, or rewrite user commits** without explicit permission.
8. **Commit at checkpoints:** milestone acceptance, interface freeze, and a standalone bug fix.
   Do not leave a milestone's work as one giant uncommitted diff.
9. **A commit that only edits `PLAN.md` is forbidden.** Keep plan updates local.
10. **WIP commits are allowed only on a personal branch**, with `wip(scope):` and a body saying
    what is broken. Never merge a WIP commit into `main`.

### 16.3 Examples

```text
feat(ir): add Graph/Value/Node with shape and dtype metadata

Replace the flat operation list with a real SSA graph so every lowering
result has a producer, users, and inferred meta. This is the base every
later pass needs.

Milestone: M1
Tests: not run (user-run required)
Commands:
  python -m pytest tests/test_graph.py -q
```

```text
fix(frontend): preserve where condition and correct softmax/dropout lowerings

The previous registry dropped the condition operand, passed the weight
argument as the softmax dim, and registered dropout twice. Fix the
constructors and add routing tests.

Milestone: M2
Tests: not run (user-run required)
Commands:
  python -m pytest tests/test_frontend_routing.py -q
```

```text
feat(loop-ir): add imperative super-program with phases and barriers

Introduce Program/Phase/Barrier and the phase verifier. No tile or
autotune decision is allowed at this layer.

Milestone: M6
Freeze: F4
Tests: not run (user-run required)
Commands:
  python -m pytest tests/test_loop_ir_interpreter.py -q
```

```text
refactor(fission): materialize cross-barrier live-outs as workspaces

Compute live-ins/live-outs, allocate workspace buffers, and support
recompute-vs-materialize. Fission output still contains no block schedule.

Milestone: M9
Freeze: F5
Tests: not run (user-run required)
Commands:
  python -m pytest tests/test_fission_equivalence.py -q
```

```text
perf(triton): tune pointwise tile and warp configs

Add bounded autotuning per final kernel and record configs in the persistent
cache. Report cold compile and warm run separately.

Milestone: M14
Tests: not run (user-run required)
Commands:
  <user benchmark command>
```

### 16.4 Pre-commit checklist

- [ ] The staged paths are exactly the files this change owns.
- [ ] `PLAN.md` is not staged.
- [ ] No generated artifacts, caches, weights, or benchmark outputs are staged.
- [ ] The message names the milestone.
- [ ] The message states what was tested and what was not.
- [ ] Any frozen interface change has a decision-log entry.
- [ ] The change does not put tile/autotune decisions before fission.
- [ ] The change does not mix IR values with raw eager tensors.

<!-- END-OF-PLAN -->
