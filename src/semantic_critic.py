"""Semantic verification and falsification utilities."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from src.hypothesis_graph import HypothesisGraph, HypothesisNode, SemanticDistribution


@dataclass
class FalsificationReport:
    """Structured result for hypothesis verification."""

    node_id: str
    semantic_residual: float
    is_falsified: bool
    physical_cause: Optional[str]
    textual_explanation: str
    cascade_deleted_nodes: List[str]
    confidence: float
    residual_category: float
    residual_feature: float
    residual_objects: float


class SemanticCritic:
    """Validate hypothesis nodes against newly observed evidence."""

    def __init__(self, cfg: dict, hypothesis_graph: HypothesisGraph):
        self.cfg = cfg
        self.hypothesis_graph = hypothesis_graph
        self.semantic_residual_threshold = cfg.get("semantic_residual_threshold", 0.5)
        self.enable_vlm_diagnosis = cfg.get("enable_vlm_causality_diagnosis", True)
        self.clip_model = None
        self.clip_preprocess = None
        self.stats = {
            "total_verifications": 0,
            "successful_verifications": 0,
            "falsifications": 0,
            "hallucination_types": {},
        }

    def set_clip_model(self, clip_model, clip_preprocess):
        self.clip_model = clip_model.eval()
        self.clip_preprocess = clip_preprocess

    @torch.no_grad()
    def encode_image(self, rgb: np.ndarray) -> torch.Tensor:
        """Return a normalized CLIP embedding of an RGB observation."""
        if self.clip_model is None or self.clip_preprocess is None:
            raise RuntimeError("Set the CLIP model and preprocessing before verification")
        device = next(self.clip_model.parameters()).device
        image = self.clip_preprocess(Image.fromarray(rgb).convert("RGB"))
        features = self.clip_model.encode_image(image.unsqueeze(0).to(device))
        return F.normalize(features[0].float(), dim=0)

    @staticmethod
    def _compute_object_residual(predicted: List[str], detected: List[str]) -> float:
        """Jaccard distance between predicted and on-site object classes (Eq. 6)."""
        def labels(objects):
            return {obj.lower().replace("_", " ").strip() for obj in objects}

        expected, actual = labels(predicted), labels(detected)
        union = expected | actual
        return 1.0 - len(expected & actual) / len(union) if union else 0.0

    def verify_hypothesis_node_arrival(
        self,
        hypothesis_node: HypothesisNode,
        actual_observation: Dict,
        scene_objects: Dict,
    ) -> FalsificationReport:
        """Verify a frontier from the new view and detections at its destination."""
        del scene_objects
        node = hypothesis_node
        if node.node_id not in self.hypothesis_graph.hypothesis_nodes:
            raise ValueError(f"Expected an unverified hypothesis: {node.node_id}")

        actual_class = actual_observation["semantic_class"]
        category = 1.0 - node.semantic_dist.get_expected_semantic_score(actual_class)
        predicted_feature = self.encode_image(node.feature)
        actual_feature = self.encode_image(actual_observation["rgb_image"])
        similarity = torch.dot(predicted_feature, actual_feature).clamp(-1, 1)
        feature = 1.0 - similarity.item()
        objects = self._compute_object_residual(
            node.expected_observation["detected_objects"],
            actual_observation["detected_objects"],
        )
        residual = (
            self.cfg.get("residual_weight_category", 0.4) * category
            + self.cfg.get("residual_weight_feature", 0.3) * feature
            + self.cfg.get("residual_weight_objects", 0.3) * objects
        )
        is_falsified = residual > self.semantic_residual_threshold
        physical_cause = None
        removed = []
        if is_falsified:
            explanation = "Semantic residual exceeds threshold"
            if self.enable_vlm_diagnosis:
                physical_cause, explanation = self._diagnose_falsification_cause(
                    node, actual_observation
                )
                if physical_cause:
                    causes = self.stats["hallucination_types"]
                    causes[physical_cause] = causes.get(physical_cause, 0) + 1

            removed = self.hypothesis_graph.refute_hypothesis(
                node.node_id, explanation, residual
            )
            self.stats["falsifications"] += 1
        else:
            explanation = f"Verified as {actual_class}"
            self.hypothesis_graph.confirm_hypothesis(
                node.node_id, actual_observation, actual_feature, residual
            )
            self.stats["successful_verifications"] += 1
        self.stats["total_verifications"] += 1

        return FalsificationReport(
            node_id=node.node_id,
            semantic_residual=residual,
            is_falsified=is_falsified,
            physical_cause=physical_cause,
            textual_explanation=explanation,
            cascade_deleted_nodes=removed,
            confidence=abs(residual - self.semantic_residual_threshold),
            residual_category=category,
            residual_feature=feature,
            residual_objects=objects,
        )

    def _diagnose_falsification_cause(
        self, hypothesis_node: HypothesisNode, actual_observation: Dict
    ) -> Tuple[Optional[str], str]:
        from src.eval_utils_gpt_aeqa import call_openai_api, encode_tensor2base64

        fallback_cause = self.detect_hallucination_in_snapshot(actual_observation)
        fallback_explanation = (
            f"Potential falsification cause: {fallback_cause}"
            if fallback_cause
            else "The observed evidence does not match the predicted semantics."
        )

        actual_image = actual_observation.get("rgb_image")
        if actual_image is None:
            return fallback_cause, fallback_explanation

        predicted_class = hypothesis_node.semantic_dist.categories[
            np.argmax(hypothesis_node.semantic_dist.probabilities)
        ]
        detected_objects = actual_observation.get("detected_objects", [])
        actual_class = actual_observation.get("semantic_class")

        expected_image = None
        if isinstance(hypothesis_node.feature, torch.Tensor):
            expected_image = hypothesis_node.feature.detach().cpu().numpy()
        elif isinstance(hypothesis_node.feature, np.ndarray):
            expected_image = hypothesis_node.feature

        try:
            actual_img_base64 = encode_tensor2base64(actual_image)
            expected_img_base64 = (
                encode_tensor2base64(expected_image) if expected_image is not None else None
            )

            sys_prompt = """You diagnose why a predicted indoor room hypothesis was falsified.
Return JSON with keys "physical_cause" and "explanation".
Use one of: mirror_reflection, glass_window, painting_poster, occlusion,
lighting_artifact, layout_mismatch, semantic_mismatch, unknown."""

            user_prompt = f"""Predicted room type: {predicted_class}
Observed room type: {actual_class}
Detected objects: {', '.join(detected_objects) if detected_objects else 'None'}
Explain the most likely physical or perceptual cause of the mismatch."""

            contents = [(user_prompt, actual_img_base64)]
            if expected_img_base64 is not None:
                contents.append(("Predicted frontier evidence", expected_img_base64))

            response = call_openai_api(sys_prompt, contents)
            if response is None:
                return fallback_cause, fallback_explanation

            import json

            start_idx = response.find("{")
            end_idx = response.rfind("}") + 1
            if start_idx == -1 or end_idx == 0:
                return fallback_cause, fallback_explanation

            payload = json.loads(response[start_idx:end_idx])
            return payload.get("physical_cause"), payload.get(
                "explanation", fallback_explanation
            )
        except Exception as exc:
            print(f"[Semantic Critic] Error in falsification diagnosis: {exc}")
            return fallback_cause, fallback_explanation

    def detect_hallucination_in_snapshot(self, snapshot_data: Dict) -> Optional[str]:
        detected_objects = {
            obj.lower() for obj in snapshot_data.get("detected_objects", []) if obj
        }
        if detected_objects & {"mirror", "glass", "window"}:
            return "mirror_reflection"

        depth = snapshot_data.get("depth")
        if depth is not None:
            try:
                depth_std = float(np.std(depth))
                if depth_std > 2.0:
                    return "lighting_artifact"
            except Exception:
                pass

        inconsistent_pairs = [
            ({"bed"}, {"toilet", "shower", "bathtub"}),
            ({"stove", "oven"}, {"bed", "pillow"}),
        ]
        for lhs, rhs in inconsistent_pairs:
            if detected_objects & lhs and detected_objects & rhs:
                return "semantic_mismatch"

        return None

    def get_statistics(self) -> Dict:
        total = max(1, self.stats["total_verifications"])
        return {
            **self.stats,
            "verification_rate": self.stats["successful_verifications"] / total,
            "falsification_rate": self.stats["falsifications"] / total,
        }


class ExpectationViolationDetector:
    """Detect expectation-observation mismatch during navigation."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.violation_threshold = cfg.get("expectation_violation_threshold", 0.6)

    def detect_violation(
        self, expected_state: Dict, observed_state: Dict
    ) -> Tuple[bool, float]:
        spatial_score = self._check_spatial_violation(expected_state, observed_state)
        semantic_score = self._check_semantic_violation(expected_state, observed_state)
        violation_score = float(np.mean([spatial_score, semantic_score]))
        return violation_score > self.violation_threshold, violation_score

    def _check_spatial_violation(self, expected: Dict, observed: Dict) -> float:
        scores = []

        if "navigable" in expected and "navigable" in observed:
            scores.append(1.0 if expected["navigable"] != observed["navigable"] else 0.0)

        if "distance" in expected and "distance" in observed:
            expected_distance = max(float(expected["distance"]), 1e-6)
            relative_error = abs(float(observed["distance"]) - expected_distance) / expected_distance
            scores.append(min(relative_error, 1.0))

        expected_obstacles = set(expected.get("obstacles", []))
        observed_obstacles = set(observed.get("obstacles", []))
        if expected_obstacles or observed_obstacles:
            intersection = len(expected_obstacles & observed_obstacles)
            union = len(expected_obstacles | observed_obstacles)
            scores.append(1.0 - intersection / max(union, 1))

        if "depth" in expected and "depth" in observed:
            try:
                mse = float(
                    np.mean(
                        (np.asarray(expected["depth"]) - np.asarray(observed["depth"])) ** 2
                    )
                )
                scores.append(min(mse / 10.0, 1.0))
            except Exception:
                pass

        return float(np.mean(scores)) if scores else 0.0

    def _check_semantic_violation(self, expected: Dict, observed: Dict) -> float:
        scores = []

        expected_room = expected.get("room_type")
        observed_room = observed.get("room_type")
        if expected_room is not None and observed_room is not None:
            scores.append(0.0 if expected_room == observed_room else 1.0)

        semantic_distribution = expected.get("semantic_distribution")
        if isinstance(semantic_distribution, SemanticDistribution) and observed_room:
            scores.append(
                1.0
                - semantic_distribution.get_expected_semantic_score(observed_room)
            )

        expected_objects = set(expected.get("expected_objects", []))
        detected_objects = set(observed.get("detected_objects", []))
        if expected_objects or detected_objects:
            unexpected_ratio = len(detected_objects - expected_objects) / max(
                len(detected_objects), 1
            )
            missing_ratio = len(expected_objects - detected_objects) / max(
                len(expected_objects), 1
            )
            scores.append(min(unexpected_ratio + missing_ratio, 1.0))

        if "expected_feature" in expected and "observed_feature" in observed:
            try:
                expected_feature = torch.as_tensor(expected["expected_feature"]).float()
                observed_feature = torch.as_tensor(observed["observed_feature"]).float()
                expected_feature = F.normalize(expected_feature, dim=-1)
                observed_feature = F.normalize(observed_feature, dim=-1)
                similarity = F.cosine_similarity(expected_feature, observed_feature, dim=-1)
                scores.append(1.0 - float(similarity.mean().item()))
            except Exception:
                pass

        incompatible_objects = {
            "bedroom": {"stove", "oven"},
            "bathroom": {"bed", "sofa"},
            "kitchen": {"bed", "bathtub"},
        }
        if observed_room in incompatible_objects:
            if detected_objects & incompatible_objects[observed_room]:
                scores.append(0.8)

        return float(np.mean(scores)) if scores else 0.0
