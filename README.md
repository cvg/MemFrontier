<p align="center">
  <h1 align="center"><ins>MemFrontier:</ins><br>Unifying Memory and Exploration for Long-Term Robot Navigation</h1>
  <p align="center">
    <a href="https://xanderyap.com/">Xander&nbsp;Yap</a><sup>1</sup>
    ·
    <a href="https://boysun045.github.io/boysun-website/">Boyang&nbsp;Sun</a><sup>1</sup>
    ·
    <a href="https://esteb37.github.io/">Esteban&nbsp;Padilla&nbsp;Cerdio</a><sup>1</sup>
    <br>
    <a href="https://sunghwanhong.github.io/">Sunghwan&nbsp;Hong</a><sup>1</sup>
    ·
    <a href="https://scholar.google.com/citations?user=YYH0BjEAAAAJ">Marc&nbsp;Pollefeys</a><sup>1,2</sup>
    ·
    <a href="https://hermannblum.net/">Hermann&nbsp;Blum</a><sup>3</sup>
    ·
    <a href="https://zuriabauer.com/">Zuria&nbsp;Bauer</a><sup>1</sup>
  </p>
  <p align="center"><sup>1</sup>ETH Zürich &nbsp; <sup>2</sup>Microsoft &nbsp; <sup>3</sup>University of Bonn</p>
  <h3 align="center">
    <a href="https://xanderyap.com/memfrontier/">ArXiv</a> |
    <a href="https://xanderyap.com/memfrontier/">Project Page</a> |
    <a href="#interactive-demo">Interactive Demo</a>
  </h3>
</p>


<p align="center">
  <img src="assets/teaser.jpg" alt="MemFrontier teaser" width="100%">
</p>

MemFrontier keeps one image-only memory of past views and unexplored frontiers, so a robot can go straight to
what it has seen and keep exploring for what it has not.

> **Isaac Sim support is coming soon.**

## Quick Start

- [Installation](#installation): two conda environments, one script
- [Data](#data): GOAT-Bench episodes and HM3D scenes
- [Interactive demo](#interactive-demo): type a goal in the browser and watch the agent find it
- [GOAT-Bench evaluation](#goat-bench-evaluation): reproduce the benchmark numbers
- [Configuration](#configuration): choosing VLMs and agent settings

## Installation

```bash
git clone --recursive https://github.com/cvg/MemFrontier.git && cd MemFrontier
bash scripts/install.sh --local-vlm
```

This creates two conda environments and downloads the model weights:

| Env | Runs |
|---|---|
| `memfrontier` | demo, benchmark and the SAM3 server |
| `memfrontier_local_vlm` | local VLM server, skip `--local-vlm` if you only use API models |

Then fill in `.env` (created by the script):

```bash
HF_TOKEN=hf_...                # needs access to https://huggingface.co/facebook/sam3
MATTERPORT_TOKEN_ID=...        # HM3D download
MATTERPORT_TOKEN_SECRET=...
OPENAI_API_KEY=...             # optional: GPT models
GEMINI_API_KEY=...             # optional: Gemini models
```


## Data

```bash
bash scripts/setup_dataset.sh                                # GOAT-Bench episodes + HM3D v0.2 val scenes
```

### Expected dataset layout

```
data/
├── goat_bench/hm3d/v1/{val_seen,val_seen_synonyms,val_unseen}/content/*.json.gz
└── scene_datasets/hm3d/val/
```

Make sure to request access from
[Matterport](https://matterport.com/habitat-matterport-3d-research-dataset) first.

## Running the servers

Segmentation and the VLM run as two local servers with tmux:

```bash
bash scripts/local/run_sam3.sh                                # SAM3 on :12184 (tmux session "sam3")
bash scripts/local/run_vlm.sh [model-id]                      # local VLM on :12185 (tmux session "vlm")
```

`model-id` is any local id from `vlm/models.py` (default `qwen3-vl-4b-instruct-local`), set the same id for
the VLM roles in the config. **The VLM server is not needed with API models. You can add an API key inside `.env`.**

## Interactive demo

```bash
conda activate memfrontier
python demo.py                              # then open http://localhost:8080
```

The demo needs the SAM3 server and a VLM. By default an API based model is selected in `config/habitat/goat-bench.yaml`. To use the local VLM server instead, set the model ids in the config to a local one.

Type any object into **Go to** and the agent starts searching. From the second goal onwards
it first queries the memory built while searching for the earlier ones.
**Reset** returns the agent to its start pose and clears the map, the memory and the history.

| Colour | Meaning |
|---|---|
| violet frustum | agent camera |
| yellow / green frustums | frontiers / the frontier currently pursued |
| cyan frustums | memory keyframes |
| red frustum | the view where a goal was found, or the memory keyframe that shows it |
| blue line | path |

Useful flags: `--start x y z [yaw]` (start pose), `--config` (default `config/habitat/goat-bench.yaml`) see more inside `demo.py`.

## GOAT-Bench evaluation

[GOAT-Bench](https://github.com/Ram81/goat-bench) episodes are sequences of object, language-description and
image goals in one scene. The scene memory is carried across the subtasks of an episode and cleared between
episodes.

```bash
conda activate memfrontier

# render the image goals needed for goat-bench
python -m utils.image_goal_utils --goat-split val_unseen

# smoke test: one episode of one scene
python benchmark/benchmark_habitat.py --goat-split val_unseen --nickname smoke --output-path output \
    --config config/habitat/goat-bench.yaml --max-scenes 1 --eval-episodes 1

# full split
python benchmark/benchmark_habitat.py --goat-split val_unseen --nickname memfrontier --output-path output \
    --config config/habitat/goat-bench.yaml

# aggregate success rate and SPL
python metrics.py --path output/<run directory>
```

- `--split i n` runs the i-th of n shards of the scene list, for parallel workers.
- `--scene <id>[,<id>]` and `--episodes 0,3` restrict the run, finished episodes are skipped on restart.
- `--no-memory` and `--no-frontier-memory` are the memory ablations.
- `--save-images` also writes the per-step debug images, memory keyframes and navigation state dumps (off by default; adds several hundred MB per episode).

Each episode writes `output/<run>/<scene>/episode-<i>/task-<k>-<goal>/result.json`, logs and an
`episode.mp4` dashboard video.

## Configuration

Agent settings live in `config/` and control camera intrinsics, frontier detection, mapping, planning, scene memory, and VLM sources.

### Choosing VLMs

set the VLMs in the config file, for example:

```yaml
segmentation_source: sam3
probabilities_source: gpt-4o        # scores frontiers for the goal
detection_source: gpt-4o            # confirms the goal object
scene_memory:
  top_k: 10                         # keyframes retrieved per query
  keyframe_vlm: gpt-4o              # verifies retrieved keyframes
  frontier_vlm: gpt-4o              # re-ranks remembered frontiers
  post_nav_verify_vlm: gpt-4o       # confirms the object on arrival
```

## Citation

If you find our work useful, please consider citing:

```bibtex
@misc{yap2026memfrontierunifyingmemoryexploration,
      title={MemFrontier: Unifying Memory and Exploration for Long-Term Robot Navigation}, 
      author={Xander Yap and Boyang Sun and Esteban Padilla-Cerdio and Sunghwan Hong and Marc Pollefeys and Hermann Blum and Zuria Bauer},
      year={2026},
      eprint={2612.26544},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.26544}, 
}
```
