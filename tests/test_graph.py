"""Deterministic checks for HGR verification and dependency bookkeeping."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from src.hypothesis_graph import (
    CognitiveDependency,
    HypothesisGraph,
    HypothesisNode,
    NodeType,
    SemanticDistribution,
    create_hypothesis_node_from_frontier,
)
from src.semantic_critic import SemanticCritic


class GraphTests(unittest.TestCase):
    def setUp(self):
        self.graph = HypothesisGraph({})
        for node_id in ["hall", "bedroom", "room", "sink", "stove", "tap"]:
            kind = NodeType.OBSERVED if node_id in {"hall", "bedroom"} else NodeType.HYPOTHESIS
            self.graph.add_node(HypothesisNode(node_id, kind))
        for parent, child in [
            ("hall", "room"),
            ("room", "sink"),
            ("room", "stove"),
            ("sink", "tap"),
            ("stove", "tap"),
            ("bedroom", "tap"),
        ]:
            self.link(parent, child)
        self.graph.add_navigation_edge("hall", "room")
        self.graph.add_navigation_edge("hall", "bedroom")
        self.graph.add_navigation_edge("bedroom", "sink")

    def link(self, parent, child):
        self.graph.add_dependency(CognitiveDependency(parent, child, "inference", 0.2, ""))

    def test_cascade_follows_dag_and_removes_incident_edges(self):
        graph = self.graph
        self.assertEqual(graph.cascade_delete("room"), ["room", "sink", "stove", "tap"])
        self.assertEqual(set(graph.nodes), {"hall", "bedroom"})
        self.assertEqual(graph.observed_nodes, set(graph.nodes))
        self.assertFalse(graph.hypothesis_nodes)
        self.assertFalse(graph.dependencies)
        self.assertEqual(graph.navigation_edges, {"hall": {"bedroom"}, "bedroom": {"hall"}})
        self.assertFalse(graph.nodes["hall"].child_ids)
        self.assertFalse(graph.nodes["bedroom"].child_ids)
        self.assertEqual(graph.get_statistics()["cascade_deletions"], 4)

    def test_dependency_cycles_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "cycle"):
            self.link("tap", "hall")
        with self.assertRaisesRegex(ValueError, "cycle"):
            self.link("sink", "sink")
        self.assertFalse(self.graph.nodes["hall"].parent_ids)
        self.assertEqual(self.graph.get_statistics()["current_dependencies"], 6)

    def test_expiry_is_not_a_refutation(self):
        self.graph.cascade_delete("room", count=False)
        self.assertEqual(self.graph.stats["cascade_deletions"], 0)
        self.assertEqual(self.graph.stats["hypothesis_nodes_falsified"], 0)
        self.assertEqual(self.graph.get_statistics()["current_navigation_edges"], 1)


class ColorEncoder(torch.nn.Module):
    """Use mean RGB vectors so that red and green are exactly orthogonal."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.inputs = []

    def encode_image(self, image):
        self.inputs.append(image)
        return image.mean(dim=(2, 3)) * self.scale


def preprocess(image):
    return torch.tensor(np.array(image)).permute(2, 0, 1).float()


class VerificationTests(unittest.TestCase):
    red = np.full((2, 2, 3), [255, 0, 0], dtype=np.uint8)
    green = np.full((2, 2, 3), [0, 255, 0], dtype=np.uint8)

    def prepare(self, probabilities=(0.75, 0.25), **settings):
        cfg = dict(enable_vlm_causality_diagnosis=False, **settings)
        self.graph = HypothesisGraph(cfg)
        self.critic = SemanticCritic(cfg, self.graph)
        self.encoder = ColorEncoder()
        self.critic.set_clip_model(self.encoder, preprocess)
        frontier = SimpleNamespace(frontier_id=1, position=np.zeros(2),
                                   orientation=np.ones(2), feature=self.red)
        self.node = create_hypothesis_node_from_frontier(
            frontier, SemanticDistribution(["kitchen", "bathroom"], probabilities)
        )
        self.node.expected_observation = {"detected_objects": ["sink", "soap_dish"]}
        self.graph.add_node(self.node)
        self.graph.add_node(HypothesisNode("sink", NodeType.HYPOTHESIS))
        self.graph.add_dependency(CognitiveDependency(
            self.node.node_id, "sink", "room_to_object", 0.2, ""
        ))

    def verify(self, rgb, objects=("sink", "Soap dish")):
        return self.critic.verify_hypothesis_node_arrival(
            self.node,
            {"semantic_class": "bathroom", "rgb_image": rgb, "detected_objects": objects},
            scene_objects={1: {"class_name": "unrelated"}},
        )

    def test_promotion_uses_observed_label_and_object_set(self):
        self.prepare()
        report = self.verify(self.red, ["sink", "sink"])
        self.assertAlmostEqual(report.residual_category, 0.75)
        self.assertAlmostEqual(report.residual_feature, 0.0)
        self.assertAlmostEqual(report.residual_objects, 0.5)
        self.assertAlmostEqual(report.semantic_residual, 0.45)
        self.assertFalse(report.is_falsified)
        self.assertEqual(self.node.observed_class, "bathroom")
        self.assertIn(self.node.node_id, self.graph.observed_nodes)
        self.assertNotIn(self.node.node_id, self.graph.hypothesis_nodes)
        self.assertEqual(set(self.node.actual_observation["detected_objects"]), {"sink"})
        self.assertEqual(self.node.child_ids, ["sink"])
        self.assertEqual(self.graph.stats["hypothesis_nodes_verified"], 1)

    def test_independent_observation_survives_refutation_of_its_premises(self):
        self.prepare()
        graph = self.graph
        room = self.node.node_id
        for premise in ("left", "right"):
            graph.add_node(HypothesisNode(premise, NodeType.HYPOTHESIS))
            graph.add_dependency(CognitiveDependency(premise, room, "inference", 0.5, ""))
            graph.add_navigation_edge(premise, room)

        self.verify(self.red)
        self.assertEqual(graph.navigation_edges[room], {"left", "right"})
        self.assertFalse(self.node.parent_ids)
        self.assertFalse(graph.nodes["right"].child_ids)
        self.assertEqual(graph.cascade_delete("left"), ["left"])
        self.assertEqual(graph.navigation_edges[room], {"right"})
        self.assertEqual(graph.observed_nodes, {room})
        self.assertEqual(graph.nodes["sink"].parent_ids, [room])
        self.assertEqual(graph.get_statistics()["current_dependencies"], 1)

    def test_threshold_equality_confirms_and_stores_actual_clip_embedding(self):
        self.prepare(probabilities=(0.5, 0.5))
        report = self.verify(self.green)
        self.assertEqual(report.residual_feature, 1.0)
        self.assertEqual(report.residual_objects, 0.0)
        self.assertEqual(report.semantic_residual, 0.5)
        self.assertFalse(report.is_falsified)
        self.assertEqual(len(self.encoder.inputs), 2)
        torch.testing.assert_close(self.node.feature, torch.tensor([0.0, 1.0, 0.0]))

    def test_refutation_deletes_the_root_and_dependents(self):
        self.prepare()
        report = self.verify(self.green, [])
        self.assertTrue(report.is_falsified)
        self.assertEqual(report.residual_objects, 1.0)
        self.assertEqual(report.cascade_deleted_nodes, [self.node.node_id, "sink"])
        self.assertFalse(self.graph.nodes)
        self.assertEqual(self.graph.stats["hypothesis_nodes_falsified"], 1)

    def test_local_deletion_keeps_the_child(self):
        self.prepare(enable_local_delete_only=True)
        report = self.verify(self.green)
        self.assertEqual(report.cascade_deleted_nodes, [self.node.node_id])
        self.assertEqual(self.graph.hypothesis_nodes, {"sink"})
        self.assertFalse(self.graph.nodes["sink"].parent_ids)
        self.assertEqual(self.graph.stats["cascade_deletions"], 0)

    def test_no_correction_preserves_the_graph_with_lower_confidence(self):
        self.prepare(enable_cascade_deletion=False)
        initial = self.node.confidence
        report = self.verify(self.green)
        self.assertTrue(report.is_falsified)
        self.assertFalse(report.cascade_deleted_nodes)
        self.assertEqual(self.graph.hypothesis_nodes, {self.node.node_id, "sink"})
        self.assertGreater(self.node.confidence, 0.0)
        self.assertLess(self.node.confidence, initial)

    def test_empty_sets_and_missing_encoder(self):
        self.prepare()
        self.assertEqual(self.critic._compute_object_residual([], []), 0.0)
        self.critic.clip_model = None
        with self.assertRaisesRegex(RuntimeError, "CLIP"):
            self.verify(self.green)
        self.assertIn(self.node.node_id, self.graph.hypothesis_nodes)


if __name__ == "__main__":
    unittest.main()
