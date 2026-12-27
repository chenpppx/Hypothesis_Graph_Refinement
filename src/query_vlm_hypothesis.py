"""Connect the hypothesis graph to the navigation and question-answering loops."""

import logging


from src.eval_utils_gpt_aeqa import format_question
from src.tsdf_planner import Frontier
from src.utils import resize_image


def update_visited_region(planner, scene, critic, pts, angle, rgb, cfg):
    """The main view is processed last by both scene pipelines."""
    if critic is None:
        return
    # The on-arrival verification already recorded this exact frame.
    if planner.arrival_pose == (*pts, angle):
        planner.arrival_pose = None
        return
    planner.record_observation(
        pts, resize_image(rgb[..., :3], cfg.prompt_h, cfg.prompt_w),
        scene.visible_classes, critic,
    )


def verify_arrival(planner, scene, critic, choice, pts, angle, cfg):
    """Use a new sensor frame even if the final move exhausts the step budget."""
    if critic is None or not isinstance(choice, Frontier):
        return
    obs, _ = scene.get_observation(pts, angle)
    rgb = obs["color_sensor"][..., :3]
    detections = scene.detection_model.predict(rgb, conf=0.1, verbose=False)[0]
    classes = scene.obj_classes.get_classes_arr()
    objects = sorted({classes[int(i)] for i in detections.boxes.cls.tolist()})
    planner.record_observation(
        pts, resize_image(rgb, cfg.prompt_h, cfg.prompt_w), objects, critic, choice,
    )
    planner.arrival_pose = (*pts, angle)


def prepare_frontier_choices(planner, step):
    """Offer the Eq. 2 winner for exploration, retaining the snapshot stop decision."""
    choices = planner.frontiers
    if planner.enable_hypothesis_refinement and choices:
        question, image = format_question(step)
        goal = planner.hypothesis_node_predictor.goal_room(question, image)
        ranking = planner.rank_frontiers_by_exploration_score(goal)
        logging.info("HGR goal %s, frontier scores (index, score): %s", goal, ranking)
        choices = [choices[i] for i, _ in ranking[:1]]
        if choices and planner.hypothesis_graph_cfg.get("use_hypothesis_node_semantics_in_prompt", True):
            f = choices[0]
            categories, probs = f.semantic_dist.get_top_k()
            step["frontier_semantic_predictions"] = [{
                "predicted_categories": categories,
                "probabilities": probs.tolist(),
                "entropy": f.semantic_dist.entropy,
            }]
            logging.info("HGR selected %s, geodesic %.3f m", f.hypothesis_node_id, f.distance)
    step["frontier_imgs"] = [frontier.feature for frontier in choices]
    return choices
