"""Core data structures for Hypothesis Graph Refinement."""

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Dict, List, Iterator, Optional, Set, Tuple, Union

import numpy as np
import torch


class NodeType(Enum):
    """Supported node types in the hypothesis graph."""

    OBSERVED = "observed"
    HYPOTHESIS = "hypothesis"
    FALSIFIED = "falsified"


class NodeStatus(Enum):
    """Lifecycle states for graph nodes."""

    ACTIVE = "active"
    PENDING = "pending"
    INVALIDATED = "invalidated"


@dataclass
class SemanticDistribution:
    """Probability distribution over candidate semantic categories."""

    categories: List[str]
    probabilities: np.ndarray
    top_k: int = 3
    entropy: float = 0.0

    def __post_init__(self):
        probs = np.asarray(self.probabilities, dtype=float)
        if probs.size == 0:
            self.probabilities = probs
            self.entropy = 0.0
            return

        total = probs.sum()
        if total > 0:
            probs = probs / total
        self.probabilities = probs

        valid_probs = probs[probs > 0]
        if valid_probs.size > 0:
            self.entropy = float(-np.sum(valid_probs * np.log(valid_probs)))

    def get_top_k(self, k: Optional[int] = None) -> Tuple[List[str], np.ndarray]:
        """Return the highest-probability categories and their scores."""

        if len(self.probabilities) == 0:
            return [], np.array([])

        k = min(k or self.top_k, len(self.probabilities))
        top_indices = np.argsort(self.probabilities)[-k:][::-1]
        top_categories = [self.categories[i] for i in top_indices]
        top_probs = self.probabilities[top_indices]
        return top_categories, top_probs

    def get_expected_semantic_score(self, target_category: str) -> float:
        """Return the probability assigned to a target category."""

        if target_category in self.categories:
            idx = self.categories.index(target_category)
            return float(self.probabilities[idx])
        return 0.0


@dataclass
class CognitiveDependency:
    """Directed dependency between two nodes."""

    parent_id: str
    child_id: str
    dependency_type: str
    confidence: float
    reasoning: str
    timestamp: float = field(default_factory=time.time)

    def is_strong_dependency(self, threshold: float = 0.8) -> bool:
        return self.confidence >= threshold


@dataclass
class HypothesisNode:
    """Unified representation for observed and inferred nodes."""

    node_id: str
    node_type: NodeType
    status: NodeStatus = NodeStatus.ACTIVE
    position: np.ndarray = None
    orientation: Optional[np.ndarray] = None
    semantic_dist: Optional[SemanticDistribution] = None
    observed_class: Optional[str] = None
    confidence: float = 0.0
    associated_object: Optional[object] = None
    feature: Optional[Union[np.ndarray, torch.Tensor]] = None
    parent_ids: List[str] = field(default_factory=list)
    child_ids: List[str] = field(default_factory=list)
    expected_observation: Optional[Dict] = None
    actual_observation: Optional[Dict] = None
    semantic_residual: float = 0.0
    falsification_reason: Optional[str] = None
    creation_time: float = field(default_factory=time.time)
    last_update_time: float = field(default_factory=time.time)
    visit_count: int = 0

    def mark_falsified(self, reason: str, residual: float):
        self.node_type = NodeType.FALSIFIED
        self.status = NodeStatus.INVALIDATED
        self.falsification_reason = reason
        self.semantic_residual = residual
        self.last_update_time = time.time()

    def upgrade_to_observed(self, observed_class: str, confidence: float):
        self.node_type = NodeType.OBSERVED
        self.observed_class = observed_class
        self.confidence = confidence
        self.last_update_time = time.time()
        self.visit_count += 1


class HypothesisGraph:
    """Graph container for hypothesis generation and falsification."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.nodes: Dict[str, HypothesisNode] = {}
        self.navigation_edges: Dict[str, Set[str]] = {}
        self.dependencies: Dict[str, List[CognitiveDependency]] = {}
        self.hypothesis_nodes: Set[str] = set()
        self.observed_nodes: Set[str] = set()
        self.falsified_nodes: Set[str] = set()
        self.stats = {
            "total_nodes_created": 0,
            "hypothesis_nodes_created": 0,
            "hypothesis_nodes_verified": 0,
            "hypothesis_nodes_falsified": 0,
            "cascade_deletions": 0,
            "total_dependencies": 0,
        }

        self.enable_local_delete_only = cfg.get("enable_local_delete_only", False)
        self.enable_cascade_deletion = cfg.get("enable_cascade_deletion", True)

    def add_node(self, node: HypothesisNode) -> str:
        node_id = node.node_id
        self.nodes[node_id] = node
        self.navigation_edges[node_id] = set()

        if node.node_type == NodeType.HYPOTHESIS:
            self.hypothesis_nodes.add(node_id)
            self.stats["hypothesis_nodes_created"] += 1
        elif node.node_type == NodeType.OBSERVED:
            self.observed_nodes.add(node_id)
        elif node.node_type == NodeType.FALSIFIED:
            self.falsified_nodes.add(node_id)

        self.stats["total_nodes_created"] += 1
        return node_id

    def add_navigation_edge(self, first_id: str, second_id: str):
        """Store a traversable connection independently of semantic dependencies."""
        if first_id == second_id:
            return
        self.navigation_edges[first_id].add(second_id)
        self.navigation_edges[second_id].add(first_id)

    def _subgraph(self, root_id: str) -> Iterator[str]:
        """Visit a dependency root and its descendants once in breadth-first order."""
        seen = {root_id}
        queue = deque([root_id])
        while queue:
            node_id = queue.popleft()
            yield node_id
            for edge in self.dependencies.get(node_id, ()):
                if edge.child_id not in seen:
                    seen.add(edge.child_id)
                    queue.append(edge.child_id)

    def add_dependency(self, dependency: CognitiveDependency):
        parent_id = dependency.parent_id
        child_id = dependency.child_id
        if parent_id not in self.nodes or child_id not in self.nodes:
            raise ValueError(f"Dependency nodes not found: {parent_id} -> {child_id}")

        if child_id in self.nodes[parent_id].child_ids:
            return
        if parent_id in self._subgraph(child_id):
            raise ValueError(f"Dependency cycle: {parent_id} -> {child_id}")
        if not 0 <= dependency.confidence <= 1:
            raise ValueError("Dependency confidence must be in [0, 1]")
        self.dependencies.setdefault(parent_id, []).append(dependency)

        if parent_id not in self.nodes[child_id].parent_ids:
            self.nodes[child_id].parent_ids.append(parent_id)
        self.nodes[parent_id].child_ids.append(child_id)

        self.stats["total_dependencies"] += 1

    def confirm_hypothesis(
        self, node_id: str, observation: Dict, feature: torch.Tensor, residual: float
    ):
        """Promote a verified region using the on-site evidence."""
        node = self.nodes[node_id]
        self.hypothesis_nodes.remove(node_id)
        self._unlink_parents(node)
        node.semantic_residual = residual
        node.actual_observation = {
            "semantic_class": observation["semantic_class"],
            "detected_objects": list(observation["detected_objects"]),
        }
        node.feature = feature
        node.upgrade_to_observed(observation["semantic_class"], 1.0 - residual)
        self.observed_nodes.add(node_id)
        self.stats["hypothesis_nodes_verified"] += 1

    def refute_hypothesis(self, node_id: str, reason: str, residual: float) -> List[str]:
        """Apply full correction or the selected Table 4 ablation."""
        node = self.nodes[node_id]
        self.stats["hypothesis_nodes_falsified"] += 1
        if self.enable_local_delete_only:
            node.mark_falsified(reason, residual)
            self._remove_node(node_id)
            return [node_id]
        if self.enable_cascade_deletion:
            node.mark_falsified(reason, residual)
            return self.cascade_delete(node_id)

        node.confidence *= max(0.0, 1.0 - residual)
        node.semantic_residual = residual
        node.falsification_reason = reason
        node.last_update_time = time.time()
        return []

    def cascade_delete(self, node_id: str, *, count: bool = True) -> List[str]:
        """Retract the root and every reachable dependent, including shared children."""
        if node_id not in self.nodes:
            return []
        removed = list(self._subgraph(node_id))
        for current_id in removed:
            self._remove_node(current_id)
        if count:
            self.stats["cascade_deletions"] += len(removed)
        return removed

    def _remove_node(self, node_id: str):
        if node_id not in self.nodes:
            return

        node = self.nodes.pop(node_id)
        node.status = NodeStatus.INVALIDATED
        self.hypothesis_nodes.discard(node_id)
        self.observed_nodes.discard(node_id)
        self.falsified_nodes.discard(node_id)
        for neighbor in self.navigation_edges.pop(node_id):
            self.navigation_edges[neighbor].remove(node_id)

        self.dependencies.pop(node_id, None)
        self._unlink_parents(node)
        for child in node.child_ids:
            self.nodes[child].parent_ids.remove(node_id)

    def _unlink_parents(self, node: HypothesisNode):
        """A real observation no longer depends on its predicted premises."""
        node_id = node.node_id
        for parent in node.parent_ids:
            self.nodes[parent].child_ids.remove(node_id)
            edges = [e for e in self.dependencies[parent] if e.child_id != node_id]
            if edges:
                self.dependencies[parent] = edges
            else:
                del self.dependencies[parent]
        node.parent_ids.clear()

    def get_active_hypothesis_nodes(self) -> List[HypothesisNode]:
        return [
            self.nodes[node_id]
            for node_id in self.hypothesis_nodes
            if self.nodes[node_id].status == NodeStatus.ACTIVE
        ]

    def get_semantic_potential(self, node_id: str, target_category: str) -> float:
        if node_id not in self.nodes:
            return 0.0

        node = self.nodes[node_id]
        if node.node_type == NodeType.OBSERVED:
            return 1.0 if node.observed_class == target_category else 0.0
        if node.node_type == NodeType.HYPOTHESIS and node.semantic_dist is not None:
            return node.semantic_dist.get_expected_semantic_score(target_category)
        return 0.0

    def get_dependency_chain(self, node_id: str) -> List[str]:
        if node_id not in self.nodes:
            return []

        chain = [node_id]
        current_id = node_id
        while current_id in self.nodes:
            node = self.nodes[current_id]
            if not node.parent_ids:
                break
            parent_id = node.parent_ids[0]
            chain.insert(0, parent_id)
            current_id = parent_id
        return chain

    def get_statistics(self) -> Dict:
        active_hypothesis_count = sum(
            1
            for node_id in self.hypothesis_nodes
            if self.nodes[node_id].status == NodeStatus.ACTIVE
        )
        created = max(1, self.stats["hypothesis_nodes_created"])
        return {
            **self.stats,
            "current_total_nodes": len(self.nodes),
            "current_navigation_edges": sum(map(len, self.navigation_edges.values())) // 2,
            "current_dependencies": sum(map(len, self.dependencies.values())),
            "current_hypothesis_nodes": len(self.hypothesis_nodes),
            "current_observed_nodes": len(self.observed_nodes),
            "current_falsified_nodes": len(self.falsified_nodes),
            "active_hypothesis_nodes": active_hypothesis_count,
            "verification_rate": self.stats["hypothesis_nodes_verified"] / created,
            "falsification_rate": self.stats["hypothesis_nodes_falsified"] / created,
        }

    def prune_falsified_nodes(self):
        falsified_list = list(self.falsified_nodes)
        for node_id in falsified_list:
            self._remove_node(node_id)
        print(f"[Hypothesis Graph] Pruned {len(falsified_list)} falsified nodes")

    def visualize_dependency_tree(self, root_node_id: Optional[str] = None) -> str:
        if root_node_id is None:
            root_nodes = [
                node_id for node_id, node in self.nodes.items() if not node.parent_ids
            ]
        else:
            root_nodes = [root_node_id]

        lines = ["Hypothesis Graph Dependency Tree:", "=" * 50]
        for root_id in root_nodes:
            self._visualize_subtree(root_id, lines, indent=0)
        return "\n".join(lines)

    def _visualize_subtree(self, node_id: str, lines: List[str], indent: int):
        if node_id not in self.nodes:
            return

        node = self.nodes[node_id]
        prefix = "  " * indent + "├─ "
        node_info = f"{prefix}[{node.node_type.value}] {node_id}"

        if node.node_type == NodeType.HYPOTHESIS and node.semantic_dist is not None:
            top_cats, top_probs = node.semantic_dist.get_top_k(3)
            pairs = [f"{cat}:{prob:.2f}" for cat, prob in zip(top_cats, top_probs)]
            node_info += f" | Top-3: {pairs}"
        elif node.node_type == NodeType.OBSERVED:
            node_info += f" | Class: {node.observed_class} ({node.confidence:.2f})"
        elif node.node_type == NodeType.FALSIFIED:
            node_info += f" | Falsified: {node.falsification_reason}"

        lines.append(node_info)
        for child_id in node.child_ids:
            self._visualize_subtree(child_id, lines, indent + 1)


def create_hypothesis_node_from_frontier(
    frontier: object,
    semantic_dist: SemanticDistribution,
    parent_node_id: Optional[str] = None,
) -> HypothesisNode:
    node_id = f"hypothesis_frontier_{frontier.frontier_id}_{int(time.time() * 1000)}"
    hypothesis_node = HypothesisNode(
        node_id=node_id,
        node_type=NodeType.HYPOTHESIS,
        status=NodeStatus.ACTIVE,
        position=frontier.position,
        orientation=frontier.orientation,
        semantic_dist=semantic_dist,
        confidence=float(np.max(semantic_dist.probabilities)),
        associated_object=frontier,
        feature=frontier.feature if hasattr(frontier, "feature") else None,
    )

    if parent_node_id is not None:
        hypothesis_node.parent_ids.append(parent_node_id)
    return hypothesis_node


def create_observed_node_from_snapshot(
    snapshot: object,
    observed_class: str,
    confidence: float,
) -> HypothesisNode:
    node_id = f"observed_snapshot_{snapshot.image}_{int(time.time() * 1000)}"
    return HypothesisNode(
        node_id=node_id,
        node_type=NodeType.OBSERVED,
        status=NodeStatus.ACTIVE,
        position=snapshot.position if hasattr(snapshot, "position") else None,
        observed_class=observed_class,
        confidence=confidence,
        associated_object=snapshot,
    )
