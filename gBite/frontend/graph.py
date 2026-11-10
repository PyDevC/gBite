"""FX -> gBite graph lowering.

The interpreter builds a ``gBite.graph.Graph`` of typed values. Every FX node
either becomes a graph node with explicit metadata from ``node.meta["val"]`` or,
when no lowering is available and strict mode is off, an explicit fallback node.
No eager tensors cross into the graph.
"""

from __future__ import annotations

import contextlib
import functools
import operator
from typing import Any, Iterator

from typing_extensions import override

import torch
from torch.fx.node import Argument, Target

from gBite.graph import Graph, GraphError, Meta, Value
from gBite.ir import TensorIndexOp, TensorOp

from .errors import LoweringError
from .fallback import (
    FallbackOp,
    FallbackRegion,
    RegionPlan,
    build_region_module,
    plan_region,
)
from .lowering import LoweredOp, lowerings, method_lowerings
from .provenance import FxProvenance
from .routing import OpRoute, route_for


_SKIPPED = object()


class FxGraphLowering(torch.fx.Interpreter):
    """Translate an FX graph into a gBite graph of SSA values."""

    def __init__(
        self,
        gm: torch.fx.GraphModule,
        example_inputs: Any,
        strict: bool = True,
        *,
        diagnostic: bool = False,
    ) -> None:
        super().__init__(gm)
        self.example_inputs = example_inputs
        self.strict = strict
        self.diagnostic = diagnostic
        # ``torch.fx.Interpreter`` reserves ``self.graph`` for the FX graph (it
        # calls ``self.graph.process_inputs`` in ``run``), so the IR graph gets
        # its own attribute.
        self.ir_graph = Graph()
        self.graph_input_names: list[str] = []
        self.graph_inputs: dict[Any, Value] = {}
        self.graph_outputs: list[Value] = []
        # ``tree_flatten`` structure of the FX output.  Dynamo-generated graphs
        # return a tuple even for a single tensor, and the compiled callable must
        # reproduce that structure or the caller indexes into the tensor.
        self.output_treedef: Any = None
        self.current_node: torch.fx.Node | None = None
        self.current_device: torch.device | None = None
        self.placeholder_idx = -1
        self._module_constants: dict[tuple[str, str], Value] = {}
        self.fallback_count = 0
        self._region_plans: dict[torch.fx.Node, RegionPlan] = {}
        self._region_values: dict[torch.fx.Node, Any] = {}
        self._fallback_node_count = 0
        self._fallback_region_count = 0

    # ------------------------------------------------------------------
    # Interpreter plumbing
    # ------------------------------------------------------------------
    def get_current_device_or_throw(self) -> torch.device:
        if self.current_device is not None:
            return self.current_device
        raise RuntimeError("No current device")

    @contextlib.contextmanager
    def set_current_device(self, device: torch.device) -> Iterator[None]:
        prior = self.current_device
        self.current_device = device
        try:
            yield
        finally:
            self.current_device = prior

    @override
    def run(self, *args: Any, **kwargs: Any) -> Graph:
        if not args and self.example_inputs is not None:
            if isinstance(self.example_inputs, (list, tuple)):
                args = tuple(self.example_inputs)
            else:
                args = (self.example_inputs,)

        if not self.strict:
            self._region_plans = self._plan_fallback_regions()

        super().run(*args, **kwargs)
        self.ir_graph.output_treedef = self.output_treedef
        self.ir_graph.set_outputs(self.graph_outputs)
        self.ir_graph.prune_dead_outputs()
        self.ir_graph.remove_dead_nodes()
        self.ir_graph.verify()
        self.ir_graph.diagnostics = self.diagnostics()
        return self.ir_graph

    def diagnostics(self) -> dict[str, Any]:
        """Summary of frontend routing decisions for diagnostics."""
        return {
            "fallback_regions": self._fallback_region_count,
            "fallback_nodes": self._fallback_node_count,
            "fallback_unplanned": self.fallback_count,
            "strict": self.strict,
        }

    @override
    def run_node(self, n: torch.fx.Node) -> Any:
        self.current_node = n
        plan = self._region_plans.get(n)
        if plan is not None:
            try:
                if n is not plan.entry:
                    return self._region_values.get(n, _SKIPPED)
                return self._lower_region(plan)
            except LoweringError:
                raise
            except Exception as exc:
                raise LoweringError(
                    f"Failed to lower fallback region at {n.name!r}: {exc}",
                    node=n,
                    target=n.target,
                ) from exc

        try:
            return super().run_node(n)
        except LoweringError:
            raise
        except Exception as exc:
            if self.current_node is None:
                raise
            raise LoweringError(
                f"Failed to lower {self.current_node.name!r}: {exc}",
                node=self.current_node,
                target=self.current_node.target,
                operands=_collect_values(
                    (self.current_node.args, self.current_node.kwargs)
                ),
            ) from exc

    # ------------------------------------------------------------------
    # Fallback regions
    # ------------------------------------------------------------------
    def _plan_fallback_regions(self) -> dict[torch.fx.Node, RegionPlan]:
        """Group unsupported FX nodes into maximal eager regions.

        A node belongs to a region when it has no lowering and produces tensor
        metadata, and it is transitively consumed by another such node. Nodes
        that produce non-tensor values cannot become graph values and stay out
        of regions; they fail explicitly if reached.
        """
        nodes = list(self.graph.nodes)
        order = {node: index for index, node in enumerate(nodes)}
        members: set[torch.fx.Node] = set()
        for node in nodes:
            if node.op in {"placeholder", "output", "get_attr"}:
                continue
            if self._node_supported(node) or _tensor_metas(node) is None:
                continue
            members.add(node)

        plans: dict[torch.fx.Node, RegionPlan] = {}
        for node in nodes:
            if node not in members or node in plans:
                continue
            plan = plan_region(node, members, order)
            for member in plan.nodes:
                plans[member] = plan
        return plans

    def _node_supported(self, node: torch.fx.Node) -> bool:
        if node.op == "call_function":
            target = node.target
            if target is operator.getitem:
                return True
            if _is_metadata_target(target):
                return True
            return route_for(target).lowering is not None
        if node.op == "call_method":
            name = str(node.target)
            return (
                name in _METADATA_METHOD_NAMES
                or name in method_lowerings
                or name == "contiguous"
            )
        if node.op == "call_module":
            try:
                module = self._get_module(node.target)
            except LoweringError:
                return False
            return self._module_handler(module) is not None
        return True

    def _lower_region(self, plan: RegionPlan) -> Any:
        self._fallback_region_count += 1
        self._fallback_node_count += len(plan.nodes)
        if not plan.escaping:
            return _SKIPPED

        module, input_values = build_region_module(self.module, plan, self.env)
        metas: list[Meta] = []
        for node in plan.escaping:
            node_metas = _tensor_metas(node)
            if node_metas is None:
                raise LoweringError(
                    f"Fallback region output {node.name!r} has no tensor metadata",
                    node=node,
                    target=node.target,
                )
            metas.extend(node_metas)

        region = FallbackRegion(
            module=module,
            input_values=input_values,
            node_names=plan.node_names,
            output_names=plan.output_names,
        )
        op = FallbackOp(
            targets=plan.targets,
            attrs={"node_count": len(plan.nodes)},
            region=region,
        )
        outputs = self.ir_graph.add_node(
            op,
            input_values,
            {"route": "fallback", "targets": list(plan.targets)},
            output_meta=metas,
            provenance=FxProvenance.from_node(plan.entry),
        )
        values = outputs if isinstance(outputs, tuple) else (outputs,)
        cursor = 0
        for node in plan.escaping:
            arity = plan.output_arities[node]
            chunk = values[cursor : cursor + arity]
            cursor += arity
            self._region_values[node] = chunk[0] if arity == 1 else tuple(chunk)
        return self._region_values.get(plan.entry, _SKIPPED)

    # ------------------------------------------------------------------
    # FX node handlers
    # ------------------------------------------------------------------
    @override
    def placeholder(
        self, target: Target, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Value:
        self.placeholder_idx += 1
        example = super().placeholder(target, args, kwargs=kwargs)
        meta_val = self._current_meta_value(example)
        meta = self._meta_from_value(meta_val)
        if meta is None:
            raise LoweringError(
                "Placeholder does not carry tensor metadata",
                node=self.current_node,
                target=target,
            )

        name = self._current_name(str(target))
        value = self.ir_graph.add_input(
            name,
            meta.shape,
            meta.dtype,
            meta.device,
            meta.layout,
        )
        self.graph_inputs[target] = value
        self.graph_input_names.append(name)
        return value

    @override
    def get_attr(
        self, target: Target, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        attr = self._get_recursive_attr(target)
        if not isinstance(attr, torch.Tensor):
            # Scalar and tuple constants stay Python values; they are not graph
            # tensors and do not participate in tensor dataflow.
            return attr

        name = self._current_name(str(target))
        return self.ir_graph.add_constant(
            name,
            tensor=attr,
            binding_path=str(target),
        )

    @override
    def call_function(
        self, target: Target, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        if target is operator.getitem:
            return self._lower_getitem(args, kwargs)

        metadata = self._lower_metadata_function(target, args)
        if metadata is not _NOT_HANDLED:
            return metadata

        route = route_for(target)
        if route.kind is OpRoute.REJECT:
            raise LoweringError(
                f"Target {target!r} mutates its input; mutation is not supported",
                node=self.current_node,
                target=target,
            )
        if route.lowering is None:
            return self._fallback_or_raise(target, args, kwargs, route.kind)

        try:
            lowered = route.lowering(*args, **kwargs)
        except LoweringError:
            raise
        except Exception as exc:
            raise LoweringError(
                f"Lowering {target!r} failed: {exc}",
                node=self.current_node,
                target=target,
                operands=_collect_values((args, kwargs)),
            ) from exc

        if not isinstance(lowered, LoweredOp):
            raise LoweringError(
                f"Lowering {target!r} returned {type(lowered).__name__}, "
                "expected LoweredOp",
                node=self.current_node,
                target=target,
            )
        return self._add_lowered(target, lowered)

    @override
    def call_method(
        self, target: Target, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        name = str(target)
        if name in {"size", "dim", "ndimension", "numel", "__len__", "item"}:
            return self._metadata_method(name, args)
        if name in {"contiguous"}:
            return args[0]

        handler = method_lowerings.get(name)
        if handler is not None:
            try:
                lowered = handler(*args, **kwargs)
            except LoweringError:
                raise
            except Exception as exc:
                raise LoweringError(
                    f"Method {name!r} lowering failed: {exc}",
                    node=self.current_node,
                    target=target,
                ) from exc
            if not isinstance(lowered, LoweredOp):
                raise LoweringError(
                    f"Method lowering {name!r} returned {type(lowered).__name__}",
                    node=self.current_node,
                    target=target,
                )
            return self._add_lowered(target, lowered)

        return self._fallback_or_raise(target, args, kwargs, OpRoute.FALLBACK)

    @override
    def call_module(
        self, target: Target, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        module = self._get_module(target)
        handler = self._module_handler(module)
        if handler is None:
            return self._fallback_or_raise(target, args, kwargs, OpRoute.FALLBACK)
        try:
            lowered = handler(target, module, args, kwargs)
        except LoweringError:
            raise
        except Exception as exc:
            raise LoweringError(
                f"Module {target!r} lowering failed: {exc}",
                node=self.current_node,
                target=target,
            ) from exc
        return self._add_lowered(target, lowered)

    @override
    def output(
        self, target: Target, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        result = super().output(target, args, kwargs)
        outputs = list(_flatten_outputs(result))
        for value in outputs:
            if not isinstance(value, Value):
                raise LoweringError(
                    "FX output contains a non-IR value; only tensor outputs "
                    "are supported",
                    node=self.current_node,
                    target=target,
                )
        self.graph_outputs = outputs
        self.output_treedef = _output_treedef(result, outputs)
        return result

    # ------------------------------------------------------------------
    # Node construction
    # ------------------------------------------------------------------
    def _add_lowered(self, target: Any, lowered: LoweredOp) -> Any:
        operands = tuple(
            operand for operand in lowered.operands if isinstance(operand, Value)
        )
        attrs = dict(lowered.attrs)
        try:
            outputs = self.ir_graph.add_node(
                lowered.op,
                operands,
                attrs,
                provenance=FxProvenance.from_node(self.current_node),
            )
        except GraphError as exc:
            raise LoweringError(
                f"Shape inference failed for {target!r}: {exc}",
                node=self.current_node,
                target=target,
                operands=operands,
            ) from exc

        inferred = outputs if isinstance(outputs, tuple) else (outputs,)
        fx_metas = None
        if self.current_node is not None:
            fx_metas = _metas_from_value(self.current_node.meta.get("val"))
        if fx_metas is not None:
            self._validate_output_meta(target, inferred, fx_metas, operands)
        return outputs

    def _validate_output_meta(
        self,
        target: Any,
        outputs: tuple[Value, ...],
        fx_metas: list[Meta],
        operands: tuple[Value, ...],
    ) -> None:
        """Check inferred metadata against FX meta, which is only a hint.

        Inference is the source of truth; FX metadata is the validation oracle.
        A disagreement is a lowering bug and must fail at the responsible node.
        """
        if len(outputs) != len(fx_metas):
            raise LoweringError(
                f"Shape inference produced {len(outputs)} output(s) for "
                f"{target!r}, but FX metadata has {len(fx_metas)}",
                node=self.current_node,
                target=target,
                operands=operands,
            )
        for index, (value, expected) in enumerate(zip(outputs, fx_metas)):
            if not _shape_matches(value.shape, expected.shape):
                raise LoweringError(
                    f"Inferred shape {value.shape} for output {index} of "
                    f"{target!r} does not match FX shape {expected.shape}",
                    node=self.current_node,
                    target=target,
                    operands=operands,
                )
            if value.dtype != expected.dtype:
                raise LoweringError(
                    f"Inferred dtype {value.dtype} for output {index} of "
                    f"{target!r} does not match FX dtype {expected.dtype}",
                    node=self.current_node,
                    target=target,
                    operands=operands,
                )

    def _fallback_or_raise(
        self,
        target: Any,
        args: tuple[Argument, ...],
        kwargs: dict[str, Any],
        kind: OpRoute,
    ) -> Any:
        if self.strict:
            raise LoweringError(
                f"No lowering registered for {target!r} and strict mode is on",
                node=self.current_node,
                target=target,
                operands=_collect_values((args, kwargs)),
            )

        node = self.current_node
        if node is None:
            raise LoweringError(
                f"No lowering registered for {target!r}",
                target=target,
                operands=_collect_values((args, kwargs)),
            )
        metas = _tensor_metas(node)
        if metas is None:
            raise LoweringError(
                f"Unsupported target {target!r} does not produce a tensor, "
                "so it cannot become a graph value",
                node=node,
                target=target,
                operands=_collect_values((args, kwargs)),
            )

        plan = RegionPlan(
            entry=node,
            nodes=(node,),
            external=tuple(node.all_input_nodes),
            escaping=(node,),
            output_arities={node: len(metas)},
        )
        self.fallback_count += 1
        return self._lower_region(plan)

    def _lower_getitem(
        self, args: tuple[Argument, ...], kwargs: dict[str, Any]
    ) -> Any:
        if len(args) < 2:
            raise LoweringError(
                "getitem expects a container and an index",
                node=self.current_node,
            )
        container, index = args[0], args[1]

        if isinstance(container, (tuple, list)):
            try:
                return container[index]
            except (IndexError, TypeError) as exc:
                raise LoweringError(
                    f"Tuple getitem failed for index {index!r}: {exc}",
                    node=self.current_node,
                ) from exc

        if not isinstance(container, Value):
            try:
                return container[index]
            except Exception as exc:
                raise LoweringError(
                    f"Cannot index {type(container).__name__} with {index!r}: {exc}",
                    node=self.current_node,
                ) from exc

        lowered = LoweredOp(
            TensorIndexOp(TensorOp.Index, [container]),
            (container,),
            {"index": index},
        )
        return self._add_lowered(operator.getitem, lowered)

    # ------------------------------------------------------------------
    # Metadata and naming
    # ------------------------------------------------------------------
    def _current_meta_value(self, fallback: Any) -> Any:
        if self.current_node is not None:
            value = self.current_node.meta.get("val")
            if value is not None:
                return value
        return fallback

    def _current_name(self, base: str) -> str:
        if self.current_node is not None and self.current_node.name:
            return str(self.current_node.name)
        return base

    def _meta_from_value(self, value: Any) -> Meta | None:
        metas = _metas_from_value(value)
        if metas and len(metas) == 1:
            return metas[0]
        return None

    def _get_recursive_attr(self, target: Target) -> Any:
        attr_itr = self.module
        for attr in str(target).split("."):
            if not hasattr(attr_itr, attr):
                raise LoweringError(
                    f"Node referenced non-existent target {target!r}",
                    node=self.current_node,
                    target=target,
                )
            attr_itr = getattr(attr_itr, attr)
        return attr_itr

    def _get_module(self, target: Target) -> torch.nn.Module:
        try:
            return self.module.get_submodule(str(target))
        except AttributeError as exc:
            raise LoweringError(
                f"Node referenced non-existent module {target!r}",
                node=self.current_node,
                target=target,
            ) from exc

    def _module_constant(
        self, target: Target, attr: str, tensor: torch.Tensor
    ) -> Value:
        key = (str(target), attr)
        if key in self._module_constants:
            return self._module_constants[key]
        binding_path = f"{target}.{attr}" if target else attr
        # The current FX node is shared by every parameter of one module
        # call, so include the attribute name to keep weight/bias names distinct.
        name = f"{self._current_name(str(target))}_{attr}"
        value = self.ir_graph.add_constant(
            name,
            tensor=tensor,
            binding_path=binding_path,
        )
        self._module_constants[key] = value
        return value

    def _lower_metadata_function(
        self, target: Any, args: tuple[Argument, ...]
    ) -> Any:
        """Fold aten size/stride/dim queries into static metadata.

        Dynamo emits ``aten.sym_size.int`` and friends for calls such as
        ``x.size(1)``. They produce integers, not tensors, so they must not
        become graph nodes. Static metadata is folded here; fully symbolic
        shape expressions are handled by the shape environment in a later
        milestone.
        """
        schema = getattr(target, "_schema", None)
        if schema is None:
            return _NOT_HANDLED
        name = str(getattr(schema, "name", "")).split("::")[-1]
        if name not in _METADATA_FUNCTION_NAMES:
            return _NOT_HANDLED
        if not args or not isinstance(args[0], Value):
            return _NOT_HANDLED

        tensor = args[0]
        if name in {"sym_dim", "dim"}:
            return len(tensor.shape)
        if name in {"sym_numel", "numel"}:
            return functools.reduce(operator.mul, tensor.shape, 1)

        index = args[1] if len(args) > 1 else None
        if name in {"sym_size", "size"}:
            if index is None:
                return tuple(tensor.shape)
            return tensor.shape[index]
        if name in {"sym_stride", "stride"}:
            layout = tensor.layout
            if layout is None or layout.strides is None:
                return None
            if index is None:
                return tuple(layout.strides)
            return layout.strides[index]
        return _NOT_HANDLED

    def _metadata_method(self, name: str, args: tuple[Argument, ...]) -> Any:
        receiver = args[0] if args else None
        if not isinstance(receiver, Value):
            if name == "item" and self.current_node is not None:
                value = self.current_node.meta.get("val")
                if not isinstance(value, torch.Tensor):
                    return value
            raise LoweringError(
                f"Method {name!r} requires an IR tensor receiver",
                node=self.current_node,
            )

        shape = receiver.shape
        if name == "size":
            if len(args) > 1:
                return shape[args[1]]
            return tuple(shape)
        if name in {"dim", "ndimension"}:
            return len(shape)
        if name == "__len__":
            return shape[0]
        if name == "numel":
            return functools.reduce(operator.mul, shape, 1)
        if name == "item":
            raise LoweringError(
                "item() is not lowerable without a concrete value",
                node=self.current_node,
            )
        raise LoweringError(f"Unknown metadata method {name!r}", node=self.current_node)

    def _module_handler(self, module: torch.nn.Module) -> Any:
        if isinstance(module, torch.nn.Linear):
            return self._lower_linear_module
        if isinstance(module, torch.nn.Embedding):
            return self._lower_embedding_module
        if isinstance(module, torch.nn.LayerNorm):
            return self._lower_layer_norm_module
        if isinstance(module, torch.nn.Dropout):
            return self._lower_dropout_module
        if isinstance(module, torch.nn.Softmax):
            return self._lower_softmax_module
        if isinstance(module, torch.nn.Identity):
            return self._lower_identity_module
        if isinstance(module, torch.nn.ReLU):
            return self._lower_unary_module(torch.relu)
        if isinstance(module, torch.nn.GELU):
            return self._lower_unary_module(torch.nn.functional.gelu)
        if isinstance(module, torch.nn.SiLU):
            return self._lower_unary_module(torch.nn.functional.silu)
        if isinstance(module, torch.nn.Tanh):
            return self._lower_unary_module(torch.tanh)
        if isinstance(module, torch.nn.Sigmoid):
            return self._lower_unary_module(torch.sigmoid)
        return None

    def _lower_linear_module(
        self,
        target: Target,
        module: torch.nn.Linear,
        args: tuple[Argument, ...],
        kwargs: dict[str, Any],
    ) -> LoweredOp:
        x = args[0]
        weight = self._module_constant(target, "weight", module.weight)
        bias = (
            self._module_constant(target, "bias", module.bias)
            if module.bias is not None
            else None
        )
        return LoweredOp(
            _IR_LINEAR(x, weight, bias),
            tuple(value for value in (x, weight, bias) if isinstance(value, Value)),
            {"bias": bias is not None},
        )

    def _lower_embedding_module(
        self,
        target: Target,
        module: torch.nn.Embedding,
        args: tuple[Argument, ...],
        kwargs: dict[str, Any],
    ) -> LoweredOp:
        x = args[0]
        weight = self._module_constant(target, "weight", module.weight)
        attrs = {
            "padding_idx": module.padding_idx,
            "max_norm": module.max_norm,
            "norm_type": module.norm_type,
            "scale_grad_by_freq": module.scale_grad_by_freq,
            "sparse": module.sparse,
        }
        return LoweredOp(
            _IR_EMBEDDING(x, weight, **attrs),
            (x, weight),
            attrs,
        )

    def _lower_layer_norm_module(
        self,
        target: Target,
        module: torch.nn.LayerNorm,
        args: tuple[Argument, ...],
        kwargs: dict[str, Any],
    ) -> LoweredOp:
        x = args[0]
        weight = (
            self._module_constant(target, "weight", module.weight)
            if module.elementwise_affine and module.weight is not None
            else None
        )
        bias = (
            self._module_constant(target, "bias", module.bias)
            if module.elementwise_affine and module.bias is not None
            else None
        )
        return LoweredOp(
            _IR_LAYER_NORM(x, tuple(module.normalized_shape), weight, bias, module.eps),
            tuple(value for value in (x, weight, bias) if isinstance(value, Value)),
            {
                "normalized_shape": tuple(module.normalized_shape),
                "eps": module.eps,
                "has_weight": weight is not None,
                "has_bias": bias is not None,
            },
        )

    def _lower_dropout_module(
        self,
        target: Target,
        module: torch.nn.Dropout,
        args: tuple[Argument, ...],
        kwargs: dict[str, Any],
    ) -> LoweredOp:
        x = args[0]
        return LoweredOp(
            _IR_DROPOUT(x, module.p, module.training, module.inplace),
            (x,),
            {"p": module.p, "training": module.training, "inplace": module.inplace},
        )

    def _lower_softmax_module(
        self,
        target: Target,
        module: torch.nn.Softmax,
        args: tuple[Argument, ...],
        kwargs: dict[str, Any],
    ) -> LoweredOp:
        x = args[0]
        return LoweredOp(
            _IR_SOFTMAX(x, module.dim),
            (x,),
            {"dim": module.dim},
        )

    def _lower_identity_module(
        self,
        target: Target,
        module: torch.nn.Identity,
        args: tuple[Argument, ...],
        kwargs: dict[str, Any],
    ) -> LoweredOp:
        return LoweredOp(_IR_ALIAS(args[0]), (args[0],), {"alias": "identity"})

    def _lower_unary_module(self, fn: Any) -> Any:
        lowering = lowerings.get(fn)
        if lowering is None:
            return None

        def handler(
            target: Target,
            module: torch.nn.Module,
            args: tuple[Argument, ...],
            kwargs: dict[str, Any],
        ) -> LoweredOp:
            return lowering(*args, **kwargs)

        return handler


_NOT_HANDLED = object()

_METADATA_FUNCTION_NAMES = {
    "sym_size",
    "sym_stride",
    "sym_numel",
    "sym_dim",
    "size",
    "stride",
    "numel",
    "dim",
}

_METADATA_METHOD_NAMES = {
    "size",
    "dim",
    "ndimension",
    "numel",
    "__len__",
    "item",
}


def _is_metadata_target(target: Any) -> bool:
    schema = getattr(target, "_schema", None)
    if schema is None:
        return False
    name = str(getattr(schema, "name", "")).split("::")[-1]
    return name in _METADATA_FUNCTION_NAMES


def _tensor_metas(node: torch.fx.Node) -> list[Meta] | None:
    return _tensor_metas_from_value(node.meta.get("val"))


def _tensor_metas_from_value(value: Any) -> list[Meta] | None:
    """Return metadata for the tensor elements of an FX value, or ``None``."""
    if isinstance(value, torch.Tensor):
        return [Meta.from_tensor(value)]
    if isinstance(value, (tuple, list)):
        metas = [
            Meta.from_tensor(item)
            for item in value
            if isinstance(item, torch.Tensor)
        ]
        return metas or None
    return None


def _shape_matches(inferred: Any, expected: Any) -> bool:
    """Compare concrete dimensions, tolerating symbolic FX dimensions."""
    inferred_tuple = tuple(inferred)
    expected_tuple = tuple(expected)
    if len(inferred_tuple) != len(expected_tuple):
        return False
    for actual_dim, expected_dim in zip(inferred_tuple, expected_tuple):
        if _is_concrete_dim(actual_dim) and _is_concrete_dim(expected_dim):
            if actual_dim != expected_dim:
                return False
    return True


def _is_concrete_dim(dim: Any) -> bool:
    return isinstance(dim, int) and not isinstance(dim, bool)


def _metas_from_value(value: Any) -> list[Meta] | None:
    if isinstance(value, torch.Tensor):
        return [Meta.from_tensor(value)]
    if isinstance(value, (tuple, list)):
        metas: list[Meta] = []
        for item in value:
            item_metas = _metas_from_value(item)
            if item_metas is None:
                return None
            metas.extend(item_metas)
        return metas or None
    return None


def _flatten_outputs(value: Any) -> Iterator[Any]:
    if isinstance(value, (tuple, list)):
        for item in value:
            yield from _flatten_outputs(item)
    else:
        yield value


def _output_treedef(result: Any, outputs: list[Value]) -> Any:
    """Capture the FX output container structure, if it is reconstructible.

    ``torch.fx.Interpreter.output`` returns whatever was passed to
    ``graph.output``.  Dynamo passes a tuple (even for one tensor), so the
    compiled callable has to return the same container instead of a bare
    tensor.  Manual FX graphs commonly pass a single node; there the treedef is
    a leaf and rebuilding returns the tensor unchanged.
    """

    try:
        from torch.utils._pytree import tree_flatten
    except Exception:  # pragma: no cover - pytree is part of torch
        return None
    try:
        leaves, treedef = tree_flatten(result)
    except Exception:  # pragma: no cover - defensive
        return None
    # Only trust the treedef when it visits the same leaves in the same order
    # as the frontend's own flattening (e.g. no dict/namedtuple surprises).
    if list(leaves) != list(outputs):
        return None
    return treedef


def _collect_values(value: Any) -> tuple[Value, ...]:
    collected: list[Value] = []

    def visit(item: Any) -> None:
        if isinstance(item, Value):
            collected.append(item)
        elif isinstance(item, (tuple, list)):
            for child in item:
                visit(child)
        elif isinstance(item, dict):
            for child in item.values():
                visit(child)

    visit(value)
    return tuple(collected)


def _IR_LINEAR(x: Any, weight: Any, bias: Any = None) -> Any:
    from gBite.ir import LinearOp

    return LinearOp(x, weight, bias)


def _IR_EMBEDDING(x: Any, weight: Any, **attrs: Any) -> Any:
    from gBite.ir import EmbeddingOp

    return EmbeddingOp(x, weight, **attrs)


def _IR_LAYER_NORM(
    x: Any,
    normalized_shape: Any,
    weight: Any = None,
    bias: Any = None,
    eps: float = 1e-5,
) -> Any:
    from gBite.ir import LayerNormOp

    return LayerNormOp(x, normalized_shape, weight, bias, eps)


def _IR_DROPOUT(
    x: Any, p: float = 0.5, training: bool = True, inplace: bool = False
) -> Any:
    from gBite.ir import DropoutOp

    return DropoutOp(x, p, training, inplace)


def _IR_SOFTMAX(x: Any, dim: int | None = None) -> Any:
    from gBite.ir import SoftmaxOp

    return SoftmaxOp(x, dim)


def _IR_ALIAS(x: Any) -> Any:
    from gBite.ir import ShapeOp, TensorOp

    return ShapeOp(TensorOp.View, x)
