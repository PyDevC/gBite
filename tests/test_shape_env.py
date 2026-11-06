"""M5 corpus: symbolic dimensions, constraints, proofs, and buckets."""

from __future__ import annotations

import unittest

from gBite.shape import (
    ShapeEnv,
    ShapeError,
    ShapeExpr,
    TorchShapeBridge,
    bound as make_bound,
    broadcast_shape,
    check_matmul_shapes,
    concrete_shape,
    divisible as make_divisible,
    equal as make_equal,
    mask_required,
    resolve_reshape,
)


class TestSymbolsAndSimplification(unittest.TestCase):
    def test_symbol_identity_does_not_depend_on_provenance(self):
        env = ShapeEnv()
        first = env.symbol("S", provenance="batch")
        second = env.symbol("T", provenance="sequence")
        same = type(first)(first.id, "renamed", "other")
        self.assertEqual(first, same)
        self.assertNotEqual(first, second)
        self.assertEqual(hash(first), hash(same))

    def test_simplify_identities_and_constants(self):
        env = ShapeEnv()
        s = env.symbol("S")
        self.assertEqual(env.simplify(s + 0), s)
        self.assertEqual(env.simplify(s * 1), s)
        self.assertEqual(env.simplify(s * 0), 0)
        self.assertEqual(env.simplify((s * 2) * 3), ShapeExpr("mul", (6, s)))
        self.assertEqual(env.simplify((s * 8) // 8), s)
        self.assertEqual(env.simplify((s + 3) - 3), s)
        self.assertEqual(env.simplify(s - s), 0)
        self.assertEqual(env.simplify((s + 1) * 0), 0)

    def test_unsupported_expression_fails_loudly(self):
        env = ShapeEnv()
        s = env.symbol("S")
        with self.assertRaises(ShapeError):
            env.simplify(ShapeExpr("unsupported", (s,)))

    def test_equality_union_and_constant_assignment(self):
        env = ShapeEnv()
        s = env.symbol("S")
        t = env.symbol("T")
        u = env.symbol("U")
        env.equal(s, t)
        env.equal(t, u)
        self.assertTrue(env.is_equal(s, u))
        self.assertTrue(env.is_equal(t, s))

        batch = env.symbol("B")
        env.equal(batch, 4)
        self.assertTrue(env.is_equal(batch, 4))
        self.assertFalse(env.is_equal(batch, 5))

    def test_binding_is_a_specialization_mode(self):
        env = ShapeEnv()
        s = env.symbol("S")
        env.divisible(s, 16)
        self.assertFalse(env.is_divisible(s, 32))

        concrete = env.specialize({"S": 128})
        self.assertTrue(concrete.is_divisible(s, 32))
        self.assertEqual(concrete.evaluate(s * 2), 256)
        self.assertFalse(env.is_specialized())
        self.assertTrue(concrete.is_specialized())


class TestDivisibilityAndBounds(unittest.TestCase):
    def test_direct_and_derived_divisibility(self):
        env = ShapeEnv()
        s = env.symbol("S")
        env.divisible(s, 8)
        self.assertTrue(env.is_divisible(s, 8))
        self.assertTrue(env.is_divisible(s, 4))
        self.assertTrue(env.is_divisible(s, 2))
        self.assertFalse(env.is_divisible(s, 3))
        self.assertTrue(env.is_divisible(2 * s, 2))
        self.assertTrue(env.is_divisible(s + s, 16))
        self.assertFalse(env.is_divisible(s + 1, 2))

    def test_alignment_is_divisibility(self):
        env = ShapeEnv()
        s = env.symbol("S")
        env.aligned(s, 128)
        self.assertTrue(env.is_divisible(s, 64))
        self.assertTrue(env.is_divisible(s, 128))
        self.assertFalse(env.is_divisible(s, 256))

    def test_bound_propagation(self):
        env = ShapeEnv()
        s = env.symbol("S")
        b = env.symbol("B")
        env.bounded(s, 1, 512)
        env.bounded(b, 1, 8)
        self.assertEqual(env.bound(s), (1, 512))
        self.assertEqual(env.bound(s + 1), (2, 513))
        self.assertEqual(env.bound(s * 2), (2, 1024))
        self.assertEqual(env.bound(s // 8), (0, 64))
        self.assertEqual(env.bound(s % 16), (0, 15))
        self.assertIsNone(env.bound(b + s) or None if False else None)
        self.assertEqual(env.bound(b + s), (2, 520))
        self.assertEqual(env.bound(b * s), (1, 4096))

    def test_unbounded_dimension_is_not_guessed(self):
        env = ShapeEnv()
        s = env.symbol("S")
        self.assertIsNone(env.bound(s))
        self.assertFalse(env.prove(make_bound(s, 1, 2)))

    def test_proof_queries(self):
        env = ShapeEnv()
        s = env.symbol("S")
        env.divisible(s, 32)
        env.bounded(s, 32, 1024)
        self.assertTrue(env.prove(make_divisible(s, 8)))
        self.assertTrue(env.prove(make_equal(s, s)))
        self.assertFalse(env.prove(make_divisible(s, 64)))


class TestGuardsAndBuckets(unittest.TestCase):
    def test_guard_set_drops_implied_constraints(self):
        env = ShapeEnv()
        s = env.symbol("S")
        env.divisible(s, 8)
        env.divisible(s, 4)
        env.bounded(s, 1, 1024)
        guards = env.guard_set()
        self.assertIn(make_divisible(s, 8), guards)
        self.assertNotIn(make_divisible(s, 4), guards)

    def test_classify_accepts_and_rejects_shape_classes(self):
        env = ShapeEnv()
        batch = env.symbol("B")
        sequence = env.symbol("S")
        env.divisible(sequence, 16)
        env.bounded(batch, 1, 8)
        program = {"B": batch, "S": sequence}

        bucket = env.classify(program, {"B": 4, "S": 128})
        self.assertIsNotNone(bucket)
        self.assertEqual(bucket["S"], 128)
        self.assertEqual(bucket.signature, (("B", 4), ("S", 128)))

        self.assertIsNone(env.classify(program, {"B": 4, "S": 100}))
        self.assertIsNone(env.classify(program, {"B": 16, "S": 128}))

    def test_classify_sequence_order_is_deterministic(self):
        env = ShapeEnv()
        batch = env.symbol("B")
        sequence = env.symbol("S")
        program = {"B": batch, "S": sequence}
        self.assertEqual(
            env.classify(program, [2, 64]).signature,
            (("B", 2), ("S", 64)),
        )


class TestSymbolicInference(unittest.TestCase):
    def test_broadcast_records_equality_for_symbolic_axes(self):
        env = ShapeEnv()
        s = env.symbol("S")
        t = env.symbol("T")
        output = broadcast_shape((s, 4), (t, 4), env=env)
        self.assertEqual(output, (s, 4))
        self.assertTrue(env.is_equal(s, t))
        self.assertTrue(any(c.kind == "equal" for c in env.constraints))

    def test_broadcast_rejects_concrete_mismatch(self):
        env = ShapeEnv()
        with self.assertRaises(ShapeError):
            broadcast_shape((2, 4), (3, 4), env=env)

    def test_symbolic_reshape_keeps_first_class_expression(self):
        env = ShapeEnv()
        s = env.symbol("S")
        output = resolve_reshape((s, 8), (-1, 8), env=env)
        self.assertEqual(len(output), 2)
        self.assertTrue(env.is_equal(output[0], s))

    def test_reshape_element_count_mismatch_is_rejected(self):
        env = ShapeEnv()
        with self.assertRaises(ShapeError):
            resolve_reshape((2, 4), (3, 3), env=env)

    def test_matmul_records_contraction_equality(self):
        env = ShapeEnv()
        k1 = env.symbol("K1")
        k2 = env.symbol("K2")
        _, output, contraction = check_matmul_shapes((2, k1), (k2, 5), env=env)
        self.assertEqual(output, (2, 5))
        self.assertEqual(contraction, k1)
        self.assertTrue(env.is_equal(k1, k2))

    def test_mask_elision_requires_proof(self):
        env = ShapeEnv()
        s = env.symbol("S")
        self.assertTrue(mask_required(s, 16, env=env))

        env.divisible(s, 16)
        self.assertFalse(mask_required(s, 16, env=env))
        self.assertFalse(mask_required(128, 16, env=env))
        self.assertTrue(mask_required(100, 16, env=env))

    def test_concrete_shape_uses_bindings(self):
        env = ShapeEnv()
        s = env.symbol("S")
        self.assertEqual(concrete_shape((2, s), {"S": 128}), (2, 128))

    def test_same_symbolic_program_for_two_sequence_lengths(self):
        env = ShapeEnv()
        s = env.symbol("S")
        env.divisible(s, 16)
        first = env.specialize({"S": 64})
        second = env.specialize({"S": 128})
        self.assertEqual(first.evaluate(s + 8), 72)
        self.assertEqual(second.evaluate(s + 8), 136)
        self.assertTrue(first.is_divisible(s, 16))
        self.assertTrue(second.is_divisible(s, 16))


class TestTorchBridge(unittest.TestCase):
    class _FakeSymInt:
        def __init__(self, name):
            self.name = name

    def test_bridge_reuses_symbol_by_identity(self):
        env = ShapeEnv()
        bridge = TorchShapeBridge(env)
        symint = self._FakeSymInt("batch")
        first = bridge.dim(symint)
        second = bridge.dim(symint)
        self.assertIs(first, second)
        self.assertEqual(first.name, "batch")
        self.assertEqual(bridge.dim(7), 7)
        self.assertEqual(bridge.shape((symint, 4)), (first, 4))


if __name__ == "__main__":
    unittest.main()
