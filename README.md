<br/>
<p align="center">
  <h1 align="center">Hypothesis Graph Refinement: Hypothesis-Driven Exploration with Cascade Error Correction for Embodied Navigation</h1>
  <p align="center">
    <a href="#">Peixin Chen</a><sup>1,2*</sup>,
    <a href="#">Guoxi Zhang</a><sup>2*</sup>,
    <a href="#">Jianwei Ma</a><sup>1,3&dagger;</sup>,
    <a href="#">Qing Li</a><sup>2&dagger;</sup>
  </p>
  <p align="center">
    <sup>1</sup>Harbin Institute of Technology &nbsp;&nbsp; <sup>2</sup>Beijing Institute for General Artificial Intelligence (BIGAI) &nbsp;&nbsp; <sup>3</sup>Peking University<br/>
    <sup>*</sup>Equal Contribution &nbsp;&nbsp; <sup>&dagger;</sup>Corresponding Author
  </p>
  <p align="center">
    <a href="https://chenpppx.github.io/Hypothesis_Graph_Refinement/">
      <img src='https://img.shields.io/badge/Project-Page-blue?style=flat&logo=Google%20chrome&logoColor=blue' alt='Project Page'>
    </a>
    <a href="https://arxiv.org/abs/2604.04108">
      <img src='https://img.shields.io/badge/Paper-PDF-red?style=flat&logo=arXiv&logoColor=red' alt='Paper PDF'>
    </a>
  </p>
</p>

---

This is the official repository of **Hypothesis Graph Refinement (HGR)**: Hypothesis-Driven Exploration with Cascade Error Correction for Embodied Navigation.

![overview](assets/overview.png)

---

## Overview

Embodied agents navigating partially observed environments face two intertwined challenges: frontiers lack semantic cues for efficient exploration, and VLM-based predictions risk embedding errors that propagate through dependent hypotheses over long horizons.

**HGR** addresses both within a unified graph-based framework. It represents frontier predictions as revisable hypothesis nodes in a dependency-aware graph memory and introduces:

1. **Semantic Hypothesis Module** — estimates context-conditioned semantic distributions over frontiers and ranks exploration targets by goal relevance, travel cost, and uncertainty.
2. **Verification-Driven Cascade Correction** — compares on-site observations against predicted semantics and, upon mismatch, retracts the refuted node together with all its downstream dependents via the dependency DAG.

Unlike additive map-building, this allows the graph to *contract* by pruning erroneous subgraphs, keeping memory reliable throughout long episodes.

## Navigation policy

Each newly discovered frontier receives a room distribution from its RGB view and local detections within `context_radius` metres. The default radius is 3.5 m. Nearby unverified object hypotheses are listed separately. A prediction that cites one of these premises acquires a dependency on it. An observation and a prediction can share a traversable path without sharing an inference dependency.

For each goal, the VLM selects one room category using the question or goal image. The controller ranks reachable frontiers by

```text
P(goal room) - 0.15 × geodesic distance in metres + 0.10 × Shannon entropy in nats
```

The VLM chooses between a memory snapshot and the highest-scoring frontier. By default the agent keeps its target until arrival and continues mapping on the way. Top-k truncation applies only to the displayed room list. Upon arrival, the agent captures a new frame and classifies the current room. The verification residual is

```text
0.4 × (1 - P(observed room))
+ 0.3 × (1 - cosine(CLIP(frontier), CLIP(arrival)))
+ 0.3 × Jaccard distance(predicted objects, detected objects)
```

A residual above 0.5 removes the hypothesis and its dependent subgraph by breadth-first traversal. The graph records the observed region in its place. A confirmed node keeps its identity and receives the observed label, object set and CLIP embedding. Revisiting an observed grid cell updates this evidence.

## Installation

Set up the conda environment (Linux, Python 3.9):

```bash
conda create -n hgr python=3.9 -y && conda activate hgr

pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118
conda install -c conda-forge -c aihabitat habitat-sim=0.2.5 headless faiss-cpu=1.7.4 -y
conda install https://anaconda.org/pytorch3d/pytorch3d/0.7.4/download/linux-64/pytorch3d-0.7.4-py39_cu118_pyt201.tar.bz2 -y

pip install omegaconf==2.3.0 open-clip-torch==2.26.1 ultralytics==8.2.31 supervision==0.21.0 opencv-python-headless==4.10.* \
  scikit-learn==1.4 scikit-image==0.22 open3d==0.18.0 hipart==1.0.4 openai==1.35.3 httpx==0.27.2 \
  numpy==1.26.4 numpy-quaternion==2023.0.4 numba==0.60.0 kornia==0.7.3 hydra-core treelib
pip install git+https://github.com/openai/CLIP.git
```

## Run Evaluation

### 1 - Preparations

#### Dataset

Please download the train and val split of [HM3D](https://aihabitat.org/datasets/hm3d-semantics/), and specify the path in `cfg/eval_aeqa.yaml` and `cfg/eval_goatbench.yaml`. For example, if your download path is `/your_path/hm3d/` that contains `/your_path/hm3d/train/` and `/your_path/hm3d/val/`, set `scene_data_path` in the config files to `/your_path/hm3d/`.

Table 5 uses `data/aeqa_questions-184.json` across 57 validation scenes. A-EQA uses the Habitat RGB-D meshes and navigation meshes with the ScanNet200 detector vocabulary. GOAT-Bench also requires semantic annotations. Set `yolo_model_name` and `sam_model_name` to the respective model files. A-EQA accepts a local ViT-B-32 checkpoint via `clip_pretrained` and defaults to `laion2b_s34b_b79k`.

#### OpenAI API Setup

Set `OPENAI_API_KEY` and, for a custom endpoint, `OPENAI_BASE_URL`. The navigation client uses OpenAI Chat Completions with GPT-4o. Defaults are in `src/const.py`.

### 2 - Run Evaluation on A-EQA

```bash
python run_aeqa_evaluation.py -cf cfg/eval_aeqa.yaml
```

To split tasks across multiple runs, use `--start_ratio` and `--end_ratio`:

```bash
python run_aeqa_evaluation.py -cf cfg/eval_aeqa.yaml --start_ratio 0.0 --end_ratio 0.5
```

Each split saves answers and distances after every episode and resumes from its output directory. Use a separate `exp_name` for each seed. For the three-seed protocol, score each run independently before averaging the three run scores.

#### A-EQA scoring

Use the [3D-Mem A-EQA evaluation data](https://github.com/yyuncong/3D-Mem-AEQA-Eval) for extra answers, prompts and reference trajectory lengths.

```bash
python score_aeqa.py results/exp_eval_aeqa --reference /path/to/3D-Mem-AEQA-Eval
```

`--check-only` checks coverage without sending requests. The default judge is `gpt-4-1106-preview`. Select an available deployment with `--judge`. The scorer converts each 1–5 mark to a 0–100 score and multiplies it by the reference trajectory length divided by the larger of the reference and walked distances in metres for LLM-Match SPL. Explicit failures and empty answers receive zero. Unattempted questions are excluded and the report records coverage. Navigation completion alone does not establish answer correctness.

Scores are saved in `aeqa_scores.json`. To evaluate previously collected integer marks keyed by question ID, pass `--marks marks.json --judge MODEL_NAME`. These results go to `aeqa_scores_external.json`.

Run the offline checks with `python -m unittest discover -s tests -v`.

### 3 - Run Evaluation on GOAT-Bench

```bash
python run_goatbench_evaluation.py -cf cfg/eval_goatbench.yaml
```

Results will be saved and printed after the script finishes. You can split tasks similarly with `--start_ratio` and `--end_ratio`. Specify the episode to evaluate for each scene with `--split`. The default `--split 1` selects 36 episodes with 278 subtasks. Image goals use the camera pose, resolution and horizontal field of view selected by the task in the dataset.

### 4 - Save Visualization

Set `save_visualization: true` to save top-down maps, egocentric views, memory snapshots and frontier views. A-EQA disables this by default.

## Repository Structure

```text
.
├── run_aeqa_evaluation.py          # A-EQA evaluation entry point
├── score_aeqa.py                   # LLM-Match and LLM-Match SPL
├── run_goatbench_evaluation.py     # GOAT-Bench evaluation entry point
├── cfg/
│   ├── eval_aeqa.yaml              # A-EQA evaluation config
│   ├── eval_goatbench.yaml         # GOAT-Bench evaluation config
│   └── concept_graph_default.yaml  # ConceptGraph SLAM parameters
├── configs/
│   └── hypothesis_config.py        # HGR configuration presets
└── src/
    ├── tsdf_planner.py             # TSDF mapping, frontier extraction, navigation
    ├── hypothesis_graph.py         # Hypothesis graph data structures and operations
    ├── hypothesis_node_predictor.py # Semantic distribution prediction for frontiers
    ├── semantic_critic.py          # Prediction residual test and cascade correction
    ├── query_vlm_hypothesis.py     # Hypothesis-aware VLM query utilities
    ├── scene_aeqa.py               # Scene management for A-EQA
    ├── scene_goatbench.py          # Scene management for GOAT-Bench
    ├── query_vlm_aeqa.py           # VLM query wrapper for A-EQA
    ├── query_vlm_goatbench.py      # VLM query wrapper for GOAT-Bench
    └── conceptgraph/               # ConceptGraph scene graph construction
```

## Acknowledgement

The codebase is built upon [OpenEQA](https://github.com/facebookresearch/open-eqa), [Explore-EQA](https://github.com/Stanford-ILIAD/explore-eqa), and [ConceptGraph](https://github.com/concept-graphs/concept-graphs). We thank the authors for their great work. We also thank the authors of [3D-Mem](https://github.com/UMass-Foundation-Model/3D-Mem) for open-sourcing their project, which provided valuable reference for our repository organization and documentation.

## Citation

```bibtex
@misc{chen2026hypothesisgraphrefinementhypothesisdriven,
      title={Hypothesis Graph Refinement: Hypothesis-Driven Exploration with Cascade Error Correction for Embodied Navigation},
      author={Peixin Chen and Guoxi Zhang and Jianwei Ma and Qing Li},
      year={2026},
      eprint={2604.04108},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2604.04108},
}
```
