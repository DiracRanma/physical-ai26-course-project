# Robot Learning from Evaluation Feedback

This repository provides a simulation-based learning framework for robot manipulation, covering three pick-and-place tasks. It includes tools for recording demonstrations in Isaac Lab using a provided state machine or keyboard teleoperation, verifying collected datasets, training imitation-learning policies with LeRobot, and evaluating trained policies using a provided rollout script.

> **Platform:** Linux with an NVIDIA GPU. Simulation runs on the host in the
> simulator environment (`make install-sim`, `make launch-sim`), or optionally
> in a Docker container; training and data verification run in the general
> environment.

**Start here: [Getting Started](docs/getting_started.md).** It walks through
the whole pipeline (setup, recording, verification, training, evaluation, and
diagnosis) and links to the detailed guides below.

## NCHU course project: Toy Blocks Collection

The team’s implementation and reproducibility resources are organized by branch. The course baseline remains on `main`; experimental changes are not merged into the original evaluator.

| Branch / resource | Purpose |
|---|---|
| [main / bonus](bonus/REPRODUCE.md) | Advanced bounded-yaw RDF/SHACL `BoundedYawAxis` audit, negative controls, public inputs and optional R68 retraining source |
| [experiment/toy-blocks-two-view-20261210](https://github.com/DiracRanma/physical-ai26-course-project/tree/experiment/toy-blocks-two-view-20261210) | Two-view collection, early data-generation and ACT training experiments ([pinned code](https://github.com/DiracRanma/physical-ai26-course-project/tree/9dc6130f7436d1793d072695392a2be8ec671050)) |
| [experiment/all-angle-first-grasp-20261221](https://github.com/DiracRanma/physical-ai26-course-project/tree/experiment/all-angle-first-grasp-20261221) | Independent full-angle stress evaluation; historical exploratory experiment ([pinned code](https://github.com/DiracRanma/physical-ai26-course-project/tree/46eba5304e859e9e699f312d261d592eafc467eb)) |
| [experiment/bounded-yaw25-20261222](https://github.com/DiracRanma/physical-ai26-course-project/tree/experiment/bounded-yaw25-20261222) | Independent bounded ±25° random-yaw evaluator ([pinned code](https://github.com/DiracRanma/physical-ai26-course-project/tree/49ffa9043edbd220b551433689c37fd7d1ee2e86)) |
| [ella/data-verification](https://github.com/DiracRanma/physical-ai26-course-project/tree/ella/data-verification) | Data verification, independent paired evaluation and diagnostic evidence; see its `e2/` directory ([pinned code](https://github.com/DiracRanma/physical-ai26-course-project/tree/916b7242678e0be02b699d80b88007d7896d1a0e)) |

**Public evidence and model selection:** [team datasets and model index](https://huggingface.co/physical-ai26-toy-blocks), [R68 final checkpoint and evaluation records](https://huggingface.co/physical-ai26-toy-blocks/toy-blocks-act-r68-preclose-dagger10-kd2-ft5k-20261223/tree/aee57de81a3253c4c5ec6c326a7ab09e7de193b6), [R64 reference checkpoint](https://huggingface.co/physical-ai26-toy-blocks/toy-blocks-act-r64-r59-firstgrasp-regrasp-kd-ft5k-20261220/tree/0ab906632f4df4480b58d298067578d0a479ef5c), [R67 sampling plan](https://huggingface.co/physical-ai26-toy-blocks/toy-blocks-act-r68-preclose-dagger10-kd2-ft5k-20261223/tree/aee57de81a3253c4c5ec6c326a7ab09e7de193b6/preclose-dagger4), and [independent evaluation results](https://huggingface.co/datasets/physical-ai26-toy-blocks/toy-blocks-ella-eval). R68 achieved 48/48 on official seed 42 and 47/48 on a separate official seed 20261223 run; independent matched evaluations do not establish significant superiority over R64. The fixed archived ±25° panel scored 36/48 (R64) versus 39/48 (R68); see the [Advanced runbook](bonus/REPRODUCE.md) for the distinction between matched archives and fresh-seed evaluations.

## Python environments

Two [uv](https://docs.astral.sh/uv/) environments are kept separate, because
Isaac Sim needs older packages (NumPy 1.26, PyTorch 2.7) than training does.

| | General environment | Simulator environment |
|---|---|---|
| Folder | `.venv` | `.venv-sim` (or the Isaac Lab container) |
| Created by | `make install-gen` | `make install-sim` |
| Activated by | `make launch-gen` (a new shell; `exit` leaves it), or `source .venv/bin/activate` | `make launch-sim` (a new shell; `exit` leaves it), or `source scripts/sim_env.sh` |
| Prompt starts with | `general` | `simulator` |
| Used for | `lerobot-train`, `lerobot-dataset-viz`, `scripts/store.py`, `hf`, `make test` | `scripts/datagen/generate.py`, `scripts/teleop.py`, `scripts/rollout.py`: everything that starts Isaac Sim |

`uv run` inside the simulator shell still uses the general environment, and
prints a harmless `VIRTUAL_ENV ... does not match` warning. Setup is described
in [Getting Started §3](docs/getting_started.md#3-step-0-set-up-the-machine).

## Pipeline

| Step | Runs in | Guide |
|---|---|---|
| 0. Set up the machine | General and simulator environment | [Getting Started §3](docs/getting_started.md#3-step-0-set-up-the-machine) |
| 1. Choose a task | – | [Getting Started §4](docs/getting_started.md#4-step-1-choose-a-task) |
| 2. Record demonstrations | Simulator environment | [Data Collection](docs/data_collection.md) |
| 3. Inspect and verify the dataset | General environment | [Dataset Visualizer](docs/lerobot_dataset_visualizer.md), [Data Verification](docs/data_verification.md) |
| 4. Train a policy | General environment | [LeRobot Training](docs/lerobot_training.md) |
| 5. Evaluate the policy | Simulator environment | [Rollout](docs/rollout.md) |
| 6. Diagnose and iterate | General environment | [Getting Started §9](docs/getting_started.md#9-step-6-diagnose-and-iterate) |

## Documentation

| Document | Content |
|---|---|
| [Getting Started](docs/getting_started.md) | End-to-end walkthrough, key terms, setup, repository layout |
| [Data Collection](docs/data_collection.md) | State machine, keyboard teleoperation, adjustable settings, recorder |
| [LeRobot Dataset Visualizer](docs/lerobot_dataset_visualizer.md) | Inspecting recorded episodes |
| [Data Verification](docs/data_verification.md) | The verification store and the three generalization axes: writing specs, verifying, comparing rollouts, querying with SPARQL |
| [Object Poses: Object Position](docs/object_pose.md) | Axis Object Poses: where the objects start |
| [Image Augmentations: Lighting](docs/image_augmentation.md) | Axis Image Augmentations: light intensity and color temperature |
| [Object Properties: Referencing Objects by Color](docs/object_property.md) | Axis Object Properties: how the task text names the objects |
| [LeRobot Training](docs/lerobot_training.md) | Training flags, multi-GPU, checkpoint layout |
| [Rollout](docs/rollout.md) | Rollout flags, eval files, policy input and output contract |
| [Adding a New Task](docs/adding_new_task.md) | Writing and registering a self-defined task |

## License

MIT — see [LICENSE](LICENSE).
