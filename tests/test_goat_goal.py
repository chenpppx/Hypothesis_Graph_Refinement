"""Check GOAT image-goal cameras without requiring a GPU renderer."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import habitat_sim as hs
from habitat_sim.utils.common import quat_to_coeffs
import numpy as np

from src.goatbench_utils import prepare_goatbench_navigation_goals
from src.scene_goatbench import Scene


class GoatGoalTest(unittest.TestCase):
    def test_split_one_uses_task_cameras(self):
        graph = hs.scene.SceneGraph()
        agent = hs.agent.Agent(
            graph.get_root_node().create_child(),
            hs.agent.AgentConfiguration(sensor_specifications=[]),
        )
        sim = SimpleNamespace(
            get_agent=lambda n: agent,
            add_sensor=lambda s, agent_id: agent._add_sensor(s),
            get_sensor_observations=lambda agent_ids: {
                "image_goal": np.zeros((512, 512, 4), dtype=np.uint8)
            },
        )
        scene = SimpleNamespace(simulator=sim)
        count = 0
        for path in Path("data/goat_bench/val_unseen/content").glob("*.json"):
            data = json.loads(path.read_text())
            episode = data["episodes"][0]
            types, goals = prepare_goatbench_navigation_goals(path.stem, episode, data["goals"])
            images = [g[0] for t, g in zip(types, goals) if t == "image"]
            tasks = [task for task in episode["tasks"] if task[1] == "image"]
            self.assertEqual(len(images), len(tasks))
            for task, goal in zip(tasks, images):
                im = goal["image_goal"]
                self.assertEqual(im, goal["image_goals"][task[3]])
                Scene.get_image_goal(scene, im)
                pose = agent.get_state().sensor_states["image_goal"]
                np.testing.assert_allclose(pose.position, im["position"], atol=1e-4)
                alignment = np.dot(quat_to_coeffs(pose.rotation), im["rotation"])
                self.assertAlmostEqual(abs(alignment), 1, places=4)
                sensor = agent._sensors["image_goal"]
                self.assertAlmostEqual(float(sensor.hfov), im["hfov"], places=2)
                self.assertEqual(list(sensor.specification().resolution), im["image_dimensions"])
                count += 1
        self.assertEqual(count, 88)
