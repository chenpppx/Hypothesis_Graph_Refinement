"""Exercise HGR through the same planning and selection calls as A-EQA."""

import json
import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from omegaconf import OmegaConf

from src.hypothesis_node_predictor import (
    HypothesisNodePredictor, compute_semantic_potential_score,
)
from src.query_vlm_aeqa import query_vlm_for_response
from src.query_vlm_hypothesis import verify_arrival
from src.tsdf_planner import Frontier, TSDFPlanner


def frontier(index, x):
    return Frontier(
        position=np.array([x, 2]), orientation=np.array([1, 0]),
        region=np.zeros((25, 25), dtype=bool), frontier_id=index,
        feature=np.full((2, 2, 3), index, dtype=np.uint8),
    )


class NavigationTest(unittest.TestCase):
    def setUp(self):
        self.planner = TSDFPlanner(
            np.array([[0., 25.], [0., 25.], [0., 2.]]), 1, 0,
            hypothesis_graph_cfg={"context_radius": 3.5},
        )
        self.planner.island = np.ones((25, 25), dtype=bool)
        self.planner.occupied = np.zeros_like(self.planner.island)
        self.planner.hypothesis_node_predictor.observed_room = Mock(return_value="office")
        self.pts = np.array([3., 0., -2.])
        self.critic = Mock()
        self.rgb = np.zeros((2, 2, 3), dtype=np.uint8)
        self.planner.record_observation(self.pts, self.rgb, ["desk"], self.critic)
        self.scene = SimpleNamespace(
            objects={1: {"class_name": "bed", "bbox": SimpleNamespace(center=np.array([4, 0, -2]))}},
            snapshots={}, pathfinder=Mock(),
        )

    def test_full_distribution_and_linear_cost(self):
        dist = HypothesisNodePredictor({"hypothesis_node_top_k_categories": 1})._distribution(
            {"bedroom": 3., "office": 1.}
        )
        self.assertEqual(dist.get_top_k()[0], ["bedroom"])
        entropy = -0.75 * math.log(0.75) - 0.25 * math.log(0.25)
        self.assertAlmostEqual(
            compute_semantic_potential_score(dist, "office", 3., {}),
            0.25 - 0.15 * 3 + 0.10 * entropy,
        )

    @patch("src.eval_utils_gpt_aeqa.call_openai_api", return_value="Frontier 0\nExplore.")
    @patch("src.hypothesis_node_predictor.call_openai_api")
    def test_geodesic_winner_reaches_controller(self, predict, decide):
        p = self.planner
        p.frontiers = [frontier(1, 4), frontier(2, 12), frontier(3, 5)]
        predict.side_effect = [
            json.dumps({str(i): {"rooms": {"bedroom": 1}, "uses": []} for i in (1, 2, 3)}),
            '{"room":"bedroom"}',
        ]
        p.get_distance = Mock(side_effect=[(20, [1]), (9, [2]), (2, None)])
        p._update_hypotheses(self.scene, self.pts)
        np.testing.assert_array_equal(p.get_distance.call_args.args[0], [3, 2])
        self.assertFalse(p.get_distance.call_args.kwargs["input_voxel"])
        contents = predict.call_args.args[1]
        self.assertIn("detections: bed", contents[1][0])
        self.assertIn("detections: none", contents[2][0])
        self.assertEqual([i for i, _ in p.rank_frontiers_by_exploration_score("bedroom")], [1, 0])
        selection = query_vlm_for_response(
            "Where is my pillow?", self.scene, p, [self.rgb],
            OmegaConf.create(dict(egocentric_views=True, prefiltering=True, top_k_categories=10)),
        )
        self.assertIs(selection[0], p.frontiers[1])
        self.assertEqual(decide.call_count, 1)
        self.assertEqual(p.hypothesis_graph.get_statistics()["current_navigation_edges"], 2)

    @patch("src.hypothesis_node_predictor.call_openai_api")
    def test_citation_propagates_refutation_but_not_to_independent_region(self, predict):
        p = self.planner
        graph = p.hypothesis_graph
        p.get_distance = Mock(return_value=(2., [1]))
        a, b, c = frontier(1, 4), frontier(2, 6), frontier(3, 18)
        p.frontiers = [a]
        predict.side_effect = [
            '{"1":{"rooms":{"kitchen":1},"uses":[]}}',
            '{"2":{"rooms":{"pantry":1},"uses":["1:oven"]},"3":{"rooms":{"gym":1},"uses":[]}}',
        ]
        p._update_hypotheses(self.scene, self.pts)
        p.frontiers.extend([b, c])
        p._update_hypotheses(self.scene, self.pts)
        contents = predict.call_args.args[1]
        self.assertIn("1:oven", contents[1][0])
        self.assertNotIn("1:oven", contents[2][0])
        self.assertEqual(len(graph.nodes[b.hypothesis_node_id].parent_ids), 2)
        graph.refute_hypothesis(a.hypothesis_node_id, "bathroom", 0.8)
        self.assertNotIn(b.hypothesis_node_id, graph.nodes)
        self.assertIn(c.hypothesis_node_id, graph.nodes)
        self.assertEqual([i for i, _ in p.rank_frontiers_by_exploration_score("gym")], [2])

    @patch("src.hypothesis_node_predictor.call_openai_api")
    def test_only_offered_premises_create_edges(self, predict):
        predict.return_value = json.dumps({
            "31": {"rooms": {"living_room": 0.55, "dining_room": 0.45},
                   "uses": ["31:sofa chair", "7:lamp"]},
            "32": {"rooms": {"kitchen": 1.0}, "uses": ["32:stove"]},
        })
        with self.assertLogs(level="WARNING"):
            result = self.planner.hypothesis_node_predictor.batch_predict_frontiers(
                [frontier(31, 4), frontier(32, 6)], {31: ["sofa chair"], 32: ["stove"]},
                "kitchen", {31: {"7:lamp": "hypothesis_7_lamp"}, 32: {}},
            )
        self.assertEqual(result[31][1], ["hypothesis_7_lamp"])
        self.assertEqual(result[32][1], [])
        self.assertAlmostEqual(result[31][0].get_expected_semantic_score("living_room"), 0.55)
        self.assertEqual(predict.call_count, 1)

    @patch("src.hypothesis_node_predictor.call_openai_api")
    def test_moving_frontier_does_not_expire_a_committed_target(self, predict):
        cfg = OmegaConf.load("cfg/eval_aeqa.yaml")
        self.assertFalse(cfg.choose_every_step)
        p = self.planner
        p.get_distance = Mock(return_value=(1.7, [1]))
        p.frontiers = [frontier(1, 4)]
        predict.return_value = '{"1":{"rooms":{"kitchen":1},"uses":[]}}'
        p._update_hypotheses(self.scene, self.pts)
        p.max_point = p.frontiers.pop()
        p._retire_frontiers()
        self.assertIn(p.max_point.hypothesis_node_id, p.hypothesis_graph.hypothesis_nodes)
        self.assertIn("1:oven", p._nearby_predictions(frontier(2, 6)))

    def test_revisit_uses_latest_observation(self):
        p = self.planner
        p.hypothesis_node_predictor.observed_room.return_value = "kitchen"
        p.record_observation(self.pts, self.rgb, ["oven"], self.critic)
        self.assertEqual(len(p.hypothesis_graph.nodes), 1)
        node = p.hypothesis_graph.nodes[p.current_observation]
        self.assertEqual(node.visit_count, 2)
        self.assertEqual(node.observed_class, "kitchen")
        self.assertEqual(node.actual_observation["detected_objects"], ["oven"])

    def test_arrival_observes_after_motion(self):
        scene, planner = Mock(), Mock()
        destination = np.array([9., 0., -2.])
        scene.get_observation.return_value = ({"color_sensor": self.rgb + 7}, None)
        scene.detection_model.predict.return_value = [
            SimpleNamespace(boxes=SimpleNamespace(cls=np.array([1])))
        ]
        scene.obj_classes.get_classes_arr.return_value = ["desk", "toilet"]
        verify_arrival(planner, scene, self.critic, frontier(1, 9), destination, 0.,
                       SimpleNamespace(prompt_w=2, prompt_h=2))
        scene.get_observation.assert_called_once_with(destination, 0.)
        args = planner.record_observation.call_args.args
        np.testing.assert_array_equal(args[1], self.rgb + 7)
        self.assertEqual(args[2], ["toilet"])
