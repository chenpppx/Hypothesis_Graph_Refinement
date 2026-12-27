"""Room semantics for observed locations, unseen frontiers and navigation goals."""

import json
import logging
from typing import Dict, List, Tuple

import numpy as np

from src.eval_utils_gpt_aeqa import call_openai_api, encode_tensor2base64
from src.hypothesis_graph import SemanticDistribution


ROOM_OBJECTS = {
    "bedroom": ["bed", "nightstand", "dresser", "wardrobe", "pillow"],
    "bathroom": ["toilet", "sink", "shower", "bathtub", "mirror"],
    "kitchen": ["stove", "oven", "refrigerator", "microwave", "sink"],
    "living_room": ["sofa", "tv", "coffee_table", "lamp"],
    "dining_room": ["dining_table", "chair"],
    "hallway": ["door", "painting", "console_table"],
    "closet": ["wardrobe", "shelf", "hanger"],
    "office": ["desk", "chair", "monitor", "keyboard"],
    "garage": ["car", "toolbox"],
    "laundry_room": ["washing_machine", "dryer"],
    "balcony": ["railing", "chair"],
    "staircase": ["stairs", "railing"],
    "entryway": ["door", "shoes"],
    "pantry": ["shelf", "food"],
    "gym": ["exercise_machine", "weights"],
}


def compute_semantic_potential_score(
    hypothesis_node_semantic_dist: SemanticDistribution,
    target_category: str,
    distance: float,
    cfg: dict,
) -> float:
    """Eq. 2, with geodesic distance in metres and entropy in nats."""
    dist = hypothesis_node_semantic_dist
    return float(
        dist.get_expected_semantic_score(target_category)
        - cfg.get("distance_weight", 0.15) * distance
        + cfg.get("entropy_weight", 0.10) * dist.entropy
    )


class HypothesisNodePredictor:
    def __init__(self, cfg: dict):
        self.enable_vlm_prediction = cfg.get("enable_vlm_hypothesis_prediction", True)
        self.top_k = cfg.get("hypothesis_node_top_k_categories", 5)
        self.goals = {}

    def _query(self, instruction, contents, parse):
        prompt = (
            "Use only these indoor categories: " + ", ".join(ROOM_OBJECTS)
            + ". " + instruction + " Return JSON only."
        )
        for _ in range(3):
            response = call_openai_api(prompt, contents)
            if response is None:
                raise RuntimeError("No response for room classification")
            try:
                return parse(json.loads(response.strip().removeprefix("```json").strip("` \n")))
            except (KeyError, TypeError, ValueError) as exc:
                logging.warning("Invalid room prediction: %s", exc)
        raise ValueError("No valid room prediction after three attempts")

    @staticmethod
    def _room(result):
        room = result["room"]
        if room not in ROOM_OBJECTS:
            raise ValueError(room)
        return room

    def goal_room(self, question, image=None):
        key = (question, image)
        if key not in self.goals:
            contents = [(question, image)] if image else [(question,)]
            self.goals[key] = self._query(
                'Select the single room most likely to contain visual evidence for '
                'this goal. Do not answer the question. Format {"room": "kitchen"}.',
                contents, self._room,
            )
        return self.goals[key]

    def observed_room(self, rgb, objects):
        return self._query(
            'Identify the agent’s present room from the image and detections. '
            'Classify the current location, not an area beyond a doorway. '
            'Format {"room": "kitchen"}.',
            [("Visible objects: " + ", ".join(objects), encode_tensor2base64(rgb))],
            self._room,
        )

    def _distribution(self, weights):
        if not isinstance(weights, dict) or not weights.keys() <= ROOM_OBJECTS.keys():
            raise ValueError("Unknown room type")
        probabilities = np.array([float(weights.get(c, 0)) for c in ROOM_OBJECTS])
        if not np.isfinite(probabilities).all() or probabilities.min() < 0 or probabilities.sum() <= 0:
            raise ValueError("Room probabilities must be nonnegative with positive mass")
        # Top-k only affects display. Both Eq. 2 and Eq. 4 need the full distribution.
        return SemanticDistribution(list(ROOM_OBJECTS), probabilities, top_k=self.top_k)

    def batch_predict_frontiers(
        self, frontiers, contexts, current_room, premises
    ) -> Dict[int, Tuple[SemanticDistribution, List[str]]]:
        if not frontiers:
            return {}
        if not self.enable_vlm_prediction:
            return {
                f.frontier_id: (self._distribution({
                    room: 1 + len(set(objects).intersection(contexts[f.frontier_id]))
                    for room, objects in ROOM_OBJECTS.items()
                }), []) for f in frontiers
            }

        contents = [(f"Current room: {current_room}.",)]
        for f in frontiers:
            local = ", ".join(contexts[f.frontier_id]) or "none"
            hints = ", ".join(premises[f.frontier_id]) or "none"
            contents.append((
                f"Frontier {f.frontier_id}. Local detections: {local}. "
                f"Nearby unverified predictions (source:object): {hints}.",
                encode_tensor2base64(f.feature),
            ))

        def parse(result):
            predictions = {}
            for f in frontiers:
                entry = result[str(f.frontier_id)]
                # Only cited hypotheses offered for this frontier are dependencies.
                # A detection from the current view cannot be its own premise.
                available = premises[f.frontier_id]
                used = []
                for name in entry["uses"]:
                    if name in available:
                        used.append(available[name])
                    else:
                        logging.warning("Frontier %s ignored unavailable premise %r", f.frontier_id, name)
                predictions[f.frontier_id] = self._distribution(entry["rooms"]), used
            return predictions

        return self._query(
            'Estimate the room distribution beyond each numbered frontier using its view '
            'and local detections. Treat nearby predictions as uncertain, not observations. '
            'List only the exact source:object keys used to derive this distribution in '
            '"uses", or [] for an independent prediction. Give all plausible categories, '
            'with probabilities summing to one per frontier. Omitted categories have zero mass. '
            'Use the actual IDs. Example '
            '{"12": {"rooms": {"kitchen": 0.7, "hallway": 0.3}, "uses": ["4:oven"]}}.',
            contents, parse,
        )
