from __future__ import annotations

from unittest import TestCase

import torch

from gBite.frontend.lowering import (
    LoweredOp,
    lowerings,
    method_lowerings,
    register_method,
)
from gBite.graph import Graph
from gBite.ir import (
    DropoutOp,
    ShapeOp,
    SoftmaxOp,
    TensorConstructOp,
    TensorIndexOp,
    TensorOp,
    TensorReduceOp,
)


def make_values():
    graph = Graph()
    x = graph.add_input("x", (2, 3), torch.float32, device="cpu")
    cond = graph.add_input("cond", (2, 3), torch.bool, device="cpu")
    a = graph.add_input("a", (2, 3), torch.float32, device="cpu")
    b = graph.add_input("b", (2, 3), torch.float32, device="cpu")
    return x, cond, a, b


class TestLoweringConstructors(TestCase):
    def test_where_keeps_the_condition(self):
        x, cond, a, b = make_values()
        lowered = lowerings[torch.where](cond, a, b)

        self.assertIsInstance(lowered.op, TensorIndexOp)
        self.assertIs(lowered.op.op, TensorOp.Where)
        self.assertEqual(lowered.op.tensors, [cond, a, b])
        self.assertEqual(lowered.operands, (cond, a, b))

    def test_softmax_uses_softmax_op(self):
        x, *_ = make_values()
        lowered = lowerings[torch.nn.functional.softmax](x, dim=-1)

        self.assertIsInstance(lowered.op, SoftmaxOp)
        self.assertEqual(lowered.op.dims, -1)
        self.assertEqual(lowered.attrs["dim"], -1)
        self.assertIsNone(lowered.attrs["dtype"])

    def test_dropout_uses_dropout_op(self):
        x, *_ = make_values()
        lowered = lowerings[torch.nn.functional.dropout](
            x, p=0.25, training=False
        )

        self.assertIsInstance(lowered.op, DropoutOp)
        self.assertEqual(lowered.op.p, 0.25)
        self.assertFalse(lowered.op.training)
        self.assertEqual(lowered.attrs["p"], 0.25)

    def test_dropout_method_is_registered_once(self):
        self.assertIn("dropout", method_lowerings)
        with self.assertRaises(ValueError):
            register_method("dropout")(lambda x: None)

    def test_mean_does_not_read_dtype_from_a_tensor_type(self):
        x, *_ = make_values()
        lowered = lowerings[torch.mean](x, dim=-1, keepdim=True)

        self.assertIsInstance(lowered.op, TensorReduceOp)
        self.assertIs(lowered.op.op, TensorOp.Mean)
        self.assertIs(lowered.op.tensor, x)
        self.assertEqual(lowered.attrs["dim"], -1)
        self.assertTrue(lowered.attrs["keepdim"])
        self.assertIsNone(lowered.attrs["dtype"])

    def test_slice_carries_full_attributes(self):
        x, *_ = make_values()
        lowered = lowerings[torch.ops.aten.slice.Tensor](x, 1, 0, 2, 1)

        self.assertIsInstance(lowered.op, ShapeOp)
        self.assertIs(lowered.op.op, TensorOp.Slice)
        self.assertEqual(lowered.attrs["args"], (1, 0, 2, 1))

    def test_alias_is_a_view_op(self):
        x, *_ = make_values()
        lowered = lowerings[torch.clone](x)

        self.assertIsInstance(lowered.op, ShapeOp)
        self.assertIs(lowered.op.op, TensorOp.View)
        self.assertEqual(lowered.operands, (x,))

    def test_lowered_op_with_attrs_does_not_mutate_the_original(self):
        x, *_ = make_values()
        lowered = LoweredOp(ShapeOp(TensorOp.View, x), (x,), {"a": 1})
        changed = lowered.with_attrs(b=2)

        self.assertEqual(lowered.attrs, {"a": 1})
        self.assertEqual(changed.attrs, {"a": 1, "b": 2})
        self.assertIs(changed.op, lowered.op)


class TestMethodLowering(TestCase):
    def test_repeat_method_takes_positional_sizes(self):
        x, *_ = make_values()
        lowered = method_lowerings["repeat"](x, 1, 128, 1)

        self.assertIsInstance(lowered.op, ShapeOp)
        self.assertIs(lowered.op.op, TensorOp.Repeat)
        self.assertEqual(lowered.attrs["args"], (1, 128, 1))

        # ``repeat`` aligns sizes to trailing dimensions, so a rank-2 input
        # gains a leading size-one axis before the multiplication.
        metas = lowered.op.infer_output_meta(
            list(lowered.operands), lowered.attrs
        )
        self.assertEqual(tuple(metas[0].shape), (1, 256, 3))

    def test_repeat_aten_form_takes_a_single_sequence(self):
        x, *_ = make_values()
        lowered = lowerings[torch.ops.aten.repeat.default](x, [1, 128, 1])

        self.assertIs(lowered.op.op, TensorOp.Repeat)
        metas = lowered.op.infer_output_meta(
            list(lowered.operands), lowered.attrs
        )
        self.assertEqual(tuple(metas[0].shape), (1, 256, 3))

    def test_mean_method_uses_the_reduction_op(self):
        x, *_ = make_values()
        lowered = method_lowerings["mean"](x, -1, keepdim=True)

        self.assertIsInstance(lowered.op, TensorReduceOp)
        self.assertIs(lowered.op.op, TensorOp.Mean)
        self.assertEqual(lowered.attrs["dim"], -1)
        self.assertTrue(lowered.attrs["keepdim"])

    def test_std_method_uses_the_std_op(self):
        from gBite.ir import StdOp

        x, *_ = make_values()
        lowered = method_lowerings["std"](x, -1, keepdim=True)

        self.assertIsInstance(lowered.op, StdOp)
        self.assertEqual(lowered.attrs["dim"], -1)
        self.assertTrue(lowered.attrs["keepdim"])


class TestConstructLowering(TestCase):
    def test_arange_builds_a_construct_op(self):
        lowered = lowerings[torch.arange](128)

        self.assertIsInstance(lowered.op, TensorConstructOp)
        self.assertIs(lowered.op.op, TensorOp.Arange)
        out = Graph().add_node(lowered.op, lowered.operands, lowered.attrs)
        self.assertEqual(tuple(out.shape), (128,))
        self.assertIs(out.dtype, torch.int64)
