from __future__ import annotations

import operator
from unittest import TestCase

import torch

from gBite.frontend.errors import LoweringError
from gBite.frontend.lowering import lowerings  # noqa: F401 - installs routes
from gBite.frontend.routing import (
    OpRoute,
    expand_targets,
    is_mutating_target,
    register_route,
    registered_routes,
    require_route,
    route_for,
)


def _opaque(x):
    return x


class TestRouting(TestCase):
    def test_pointwise_targets_are_tensor_routes(self):
        for target in (
            operator.add,
            torch.add,
            torch.relu,
            torch.ops.aten.add.Tensor,
            torch.ops.aten.tanh.default,
        ):
            with self.subTest(target=target):
                self.assertIs(route_for(target).kind, OpRoute.TENSOR)

    def test_compute_targets_are_separate_route(self):
        self.assertIs(route_for(torch.matmul).kind, OpRoute.COMPUTE)
        self.assertIs(route_for(torch.ops.aten.linear.default).kind, OpRoute.COMPUTE)

    def test_layout_targets_are_separate_route(self):
        self.assertIs(route_for(torch.reshape).kind, OpRoute.LAYOUT)
        self.assertIs(route_for(torch.ops.aten.view.default).kind, OpRoute.LAYOUT)

    def test_unknown_target_falls_back(self):
        self.assertIs(route_for(_opaque).kind, OpRoute.FALLBACK)

    def test_inplace_operators_are_rejected(self):
        self.assertTrue(is_mutating_target(operator.iadd))
        self.assertIs(route_for(operator.iadd).kind, OpRoute.REJECT)

    def test_method_style_inplace_names_are_rejected(self):
        self.assertTrue(is_mutating_target("add_"))
        self.assertTrue(is_mutating_target("masked_fill_"))
        self.assertIs(route_for("add_").kind, OpRoute.REJECT)

    def test_dunder_names_are_not_treated_as_mutating(self):
        self.assertFalse(is_mutating_target("__len__"))
        self.assertFalse(is_mutating_target("size"))

    def test_out_overloads_are_rejected(self):
        self.assertTrue(is_mutating_target(torch.ops.aten.add.out))
        self.assertIs(route_for(torch.ops.aten.add.out).kind, OpRoute.REJECT)

    def test_require_route_rejects_fallback_and_mutation(self):
        with self.assertRaises(LoweringError):
            require_route(_opaque)
        with self.assertRaises(LoweringError):
            require_route(operator.iadd)

    def test_registering_the_same_target_twice_fails(self):
        target = object()
        register_route(target, OpRoute.CONSTANT)
        with self.assertRaises(ValueError):
            register_route(target, OpRoute.CONSTANT)

    def test_route_table_is_read_only(self):
        with self.assertRaises(TypeError):
            registered_routes()[operator.add] = None  # type: ignore[index]

    def test_packet_expansion_skips_out_overloads(self):
        targets = expand_targets(torch.ops.aten.add)
        self.assertTrue(targets)
        self.assertIn(torch.ops.aten.add.Tensor, targets)
        self.assertFalse(
            any(
                getattr(getattr(target, "_schema", None), "overload_name", "") == "out"
                for target in targets
            )
        )
