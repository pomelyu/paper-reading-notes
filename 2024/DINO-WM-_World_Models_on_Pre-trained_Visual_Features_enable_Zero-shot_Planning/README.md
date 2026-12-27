# DINO-WM: World Models on Pre-trained Visual Features enable Zero-shot Planning

- **Authors:** Gaoyue Zhou, Hengkai Pan, Yann LeCun, Lerrel Pinto
- **Affiliations:** New York University, Meta FAIR
- **Published:** [arXiv:2411.04983](https://arxiv.org/abs/2411.04983), November 2024 · [Reviewed version](resources/paper.md) v2, February 1, 2025
- **Keywords:** visual planning, offline world models, DINOv2, latent dynamics, goal reaching
- **Webpage:** https://dino-wm.github.io/
- **GitHub:** https://github.com/gaoyuezhou/dino_wm

---

## Pass 1 — Bird's-Eye View

| C | Assessment |
|---|---|
| **Category** | Empirical model-based control study in six simulated environments. |
| **Context** | Visual foresight searches over actions. DINOv2 supplies a spatial representation in which to predict and score their consequences. |
| **Correctness** | The encoder ablation supports spatial features for precise control. Reward-free adaptations of competing systems test a narrower claim than their original benchmarks. |
| **Contributions** | One frozen feature space supplies prediction targets and a test-time goal metric. A frame-level mask lets a temporal predictor use spatial context without seeing future frames. |
| **Clarity** | Figure 2 makes the training and planning boundary clear. Appendix A.9 leaves two preprocessing details unresolved. |

**30-second summary.** Imagine pushing a T-shaped block. Two images can contain the same objects yet differ by a small rotation that determines success. DINO-WM keeps a vector at each image patch, predicts how actions will change those vectors, and searches for actions that bring the predicted grid close to a goal image's grid. On Push-T, replacing a global DINOv2 token with patches raises success from 44% to 90%. The model has already learned the environment's dynamics. Zero-shot refers to solving a new goal without training a goal-specific policy.

## Pass 2 — Careful Read

### Core Idea in One Sentence

Learn to predict where visual features will move under candidate actions, then use the same features to decide which action sequence best reaches a target image.

### Method / Approach

- **Encode frames.** Freeze DINOv2 and preserve patch locations. Represent the current image and the goal with the same encoder.
- **Learn transitions.** Broadcast encoded actions and available proprioception across patches. Train a causal transformer on offline sequences with next-frame feature regression.
- **Plan online.** Use CEM[^1] to refine action sequences and MPC[^2] to correct prediction errors after executing a short prefix. An optional decoder serves visualization.

#### Train Data

| Name | Usage | Proposed by |
|---|---|---|
| PointMaze | 2,000 random trajectories of 100 steps with force control and inertia. | D4RL |
| Wall | 1,920 random trajectories of 50 steps in a fixed two-room layout. | DINO-WM |
| Reacher | 3,000 trajectories of 100 steps for two-joint arm dynamics. | DeepMind Control Suite |
| Push-T | 18,500 trajectories from noisy replays of released expert trajectories, 100–300 steps. | Diffusion Policy |
| Rope Manipulation | 1,000 random trajectories from randomized rope configurations. | AdaptiGraph |
| Granular Manipulation | 1,000 random trajectories from a fixed initial configuration. Also supplies the GranularRandom model. | — |
| WallRandom | 10,240 random trajectories of 50 steps across wall and door placements. | DINO-WM |
| PushObj | 20,000 random trajectories of 100 steps with four training shapes. | DINO-WM |
| ImageNet-1k | Pretraining of the ResNet-18 comparison encoder only. | ImageNet |

#### Evaluation/Validation Data

| Name | Usage | Proposed by |
|---|---|---|
| PointMaze | Reach the target ball position in a maze. | D4RL |
| Wall | Cross the doorway to reach the opposite room. | DINO-WM |
| Reacher | Match the entire arm pose, including the elbow. | DeepMind Control Suite |
| Push-T | Match pusher and block poses for goals feasible within 25 steps. The green T is a reference marker. | Diffusion Policy |
| Rope Manipulation | Compare final and target rope configurations under translations and rotations. | AdaptiGraph |
| Granular Manipulation | Gather particles into squares of varying size and location from validation starts. | — |
| WallRandom | Test held-out wall and door positions. | DINO-WM |
| PushObj | Match pusher and object poses on two unseen shapes. | DINO-WM |
| GranularRandom | Test the fixed-count model with fewer than half as many particles. | DINO-WM |

### Key Results

Tables 1–2. The first four columns report success over 50 start–goal pairs each. Rope and Granular report Chamfer distance over ten cases each. Lower distance is better.

| Model or encoder | Maze ↑ | Wall ↑ | Reach ↑ | Push-T ↑ | Rope ↓ | Granular ↓ |
|---|---:|---:|---:|---:|---:|---:|
| IRIS | .74 | .04 | .18 | .32 | 1.11 | .37 |
| DreamerV3 | **1.00** | **1.00** | .64 | .30 | 2.49 | 1.05 |
| TD-MPC2 | .00 | .00 | .00 | .00 | 2.52 | 1.21 |
| R3M | .94 | .34 | .40 | .42 | 1.13 | .95 |
| ResNet-18 | .98 | .12 | .06 | .20 | 1.08 | .90 |
| DINOv2 global token | .96 | .58 | .60 | .44 | .84 | .79 |
| **DINO-WM** | .98 | .96 | **.92** | **.90** | **.41** | **.26** |

- **Unseen configurations (Table 3).** WallRandom reaches .82 versus .76 for DreamerV3. PushObj reaches .34 versus .18 for the best alternatives. GranularRandom yields .63 versus .86 for IRIS. Even the leading method misses roughly two thirds of unseen-shape goals.
- **History (Table 6).** With one, two and three frames, masked Push-T success is .76, .88 and .92. Without the mask it is .76, .36 and .08. The effect appears only when future frames could leak into training.
- **Data and loss (Tables 5 and 7).** Push-T success climbs from .08 at 200 trajectories to .72 at 5,000 and .92 at 18,500. Adding decoder loss drops .92 to .80. The main comparison and Table 8 report .90. The paper gives no reason for the two-point difference.
- **Feedback (Table 8).** Replanning lifts Wall from .74 to .96 and Push-T from .86 to .90 over open-loop CEM. Gradient descent reaches .28 on Push-T.

### Strengths

- **Useful control experiment.** The global-token comparison holds the pretrained model family fixed and shows where spatial detail matters most.
- **Separate measurements.** The paper measures executed outcomes as well as decoded predictions. On Push-T, 200 trajectories already yield .949 structural similarity despite only .08 planning success.

### Weaknesses / Open Questions

1. **Data provenance.** Appendix A.1 describes noisy expert replays for Push-T. Training needs no expert action target for imitation, yet demonstrations influence which contacts the predictor sees.
2. **Baseline scope.** The authors remove reward and task information and apply planning to the learned models. TD-MPC2 normally uses reward supervision to shape its representation.
3. **Precision.** Two additional successes change a 50-case result by four percentage points. Tables 1–3 give no uncertainty across training seeds.
4. **Deployment.** All six suites are simulated. Camera motion, occlusion and control latency remain open issues.

### References to Follow Up

1. **DINOv2: Learning Robust Visual Features without Supervision** — Oquab et al., TMLR 2024. Explains the frozen patch representation.
2. **Visual Foresight: Model-Based Deep Reinforcement Learning for Vision-Based Robotic Control** — Ebert et al., arXiv 2018. Traces the action-search loop back to visual prediction.
3. **Diffusion Policy: Visuomotor Policy Learning via Action Diffusion** — Chi et al., RSS 2023. Provides the original Push-T setting and a useful comparison for goal definitions.

## Pass 3 — Virtual Re-implementation

### Detailed Technical Summary

![Figure 2. Frozen visual features connect transition learning to action search.](resources/2fa4a1bf91d0f34e87c689fbc1211fe3_img.jpg)

**Construct a sequence.** Sample a contiguous window of $H+1$ observations at the configured stride. Keep actions aligned with the intervals between retained observations. Table 11 uses history 3 and stride 5 for PointMaze, Reacher, Push-T and PushObj, history 1 and stride 5 for both Wall variants, and history 1 and stride 1 for Rope and Granular. Keep the history length distinct from the planning horizon $T$ .

**Represent each patch.** Let $z_t=E(o_t)$ be the frozen patch grid, with $N$ patches and width $D$ . Appendix A.9 describes 196 patches of width 384. Encode the action with an MLP to ten dimensions. Concatenate that embedding and any encoded proprioception to every patch of that frame. This preserves a spatial token per location while giving every location access to the same command.

**Predict all training targets in parallel.** The predictor consumes embeddings directly. Use six ViT blocks, 16 attention heads and MLP width 2,048, about 19 million parameters. A query at frame $t$ can attend to every patch at frame $s$ when $s \le t$ . Masking individual patches in raster order would wrongly hide parts of the current image. Feed ground-truth histories during training and shift targets one frame forward. A mean-reduced form of the visual loss is

```math
\hat z_{t+1}=F_\theta(z_{0:t},a_{0:t},p_{0:t}),\qquad
\mathcal L=\frac{1}{HND}\sum_{t=0}^{H-1}\sum_{i=1}^{N}
\left\|\hat z_{t+1}^{i}-E(o_{t+1})^{i}\right\|_2^2 .
```

Here $p$ denotes optional proprioception. Keep the encoder fixed. Train the optional image decoder on detached features so reconstruction gradients cannot alter the predictor. At rollout time, append predictions to the history and retain its most recent $H$ frames.

**Search in action space.** Encode the goal once. Sample length-$T$ action sequences from a Gaussian, roll each forward from the same observed history and minimize

```math
J(a_{0:T-1})=\frac{1}{ND}\sum_{i=1}^{N}
\left\|\hat z_T^i-E(o_g)^i\right\|_2^2 .
```

Refit the Gaussian mean and covariance to the lowest-cost candidates and repeat. Execute a prefix of the best plan, observe the real state, replace imagined history with observations and optimize again. Only the terminal prediction enters this cost. A route through a doorway can temporarily increase distance to the goal. A horizon too short to reveal the benefit can still trap the planner against the wall.

### Datasets

The [training](#train-data) and [evaluation](#evaluationvalidation-data) tables above follow §§4.1–4.5 and Appendix A.1–A.2. The dataset origins identify the underlying benchmarks. Zhou et al. generate the dynamics trajectories. For a replication, split by trajectory before extracting overlapping windows and reserve layouts or shapes at the environment level for the transfer tests.

### Hidden Assumptions

1. Corresponding patch locations must remain comparable across start and goal views. A camera shift can introduce a large error even at the correct physical state.
2. Low feature error must rank reachable plans sensibly. Exact reconstruction is unnecessary, but a representation invariant to block orientation could rank a failed push highly.
3. The short history must resolve hidden velocity or contact state. Replanning corrects drift only after the system has executed the first actions.

### Reproducibility Notes

- **Training.** Table 12 uses AdamW, batch 32 and 100 epochs. Learning rates are 0.00005 for the predictor, 0.0005 for the action encoder and 0.0003 for the decoder. Start with the [authors' configurations](https://github.com/gaoyuezhou/dino_wm/tree/main/conf).
- **Input checks.** Section 4.1 and Table 12 report 224-pixel images. Appendix A.9 describes a 196-pixel encoder input. Log both raw and transformed shapes before assuming a particular grid.
- **Sequence checks.** Appendix A.1 describes 20 steps for Rope and Granular while Table 11 lists five. Inspect the released trajectories for segmentation before computing training sample counts.
- **Compute.** Table 10 reports 0.014 seconds per batch of 32 predictions on an NVIDIA A6000 and 53 seconds for the reported CEM planning run (100 × 10). A forward pass alone gives a misleading estimate of control latency. Record horizon, elite count, executed prefix and total model calls separately.

### Ideas for Future Work

1. **Test the metric directly.** Compare goal-distance rankings using true simulator observations and predicted observations for identical candidate sequences. The gap isolates dynamics error from goal-metric error.
2. **Measure contact coverage.** Match the trajectory counts of noisy replay and random exploration, then stratify success by contact angle and block rotation.
3. **Budget planning time.** Warm-start the next search with the unexecuted suffix and compare success at a fixed wall-clock budget.

## Pass 4 — Modern Perspective Review (as of December 2026)

### What Has Changed Since Publication

- **Feature geometry is now an explicit experimental variable.** [SCALE](https://arxiv.org/abs/2608.16287) compares the geometry inherited from DINO-WM with representations learned end to end in LeWorldModel. It tests whether calibrating latent distances to physical state improves action selection.
- **Encoder comparisons need a planning budget.** A global vector and a patch grid impose different costs per rollout. The original accuracy comparison leaves open how many candidates each method could evaluate under the same deadline.

### Has the Community Accepted the Claims?

The narrower claim has follow-up support. SCALE treats DINO-WM as a reference for useful goal-distance geometry and tries to recover that property in a learned representation. This also challenges the necessity of a frozen backbone. The original experiments establish a strong simulated planning baseline, with limited evidence for transfer to unseen object dynamics.

---

### Comparison Papers

#### Predecessors

| Paper | Authors | Year | Relation |
|---|---|---|---|
| DINOv2: Learning Robust Visual Features without Supervision | Oquab et al. | 2024 | Supplies both patch features and the global-token control. |
| Visual Foresight: Model-Based Deep Reinforcement Learning for Vision-Based Robotic Control | Ebert et al. | 2018 | Searches for actions by predicting visual consequences. |

#### Contemporaries / Competitors

| Paper | Authors | Year | Relation |
|---|---|---|---|
| Transformers are Sample-Efficient World Models | Micheli et al. | 2023 | IRIS predicts discrete visual tokens. |
| Mastering Diverse Domains through World Models | Hafner et al. | 2023 | DreamerV3 wins both simple navigation tasks in Table 1. |
| TD-MPC2: Scalable, Robust World Models for Continuous Control | Hansen et al. | 2024 | Tests a normally reward-shaped latent model without reward labels. |
| R3M: A Universal Visual Representation for Robot Manipulation | Nair et al. | 2022 | Global manipulation-video features in Table 2. |
| Deep Residual Learning for Image Recognition | He et al. | 2016 | ImageNet-pretrained ResNet-18 in Table 2. |
| Learning to Act from Actionless Videos through Dense Correspondences | Ko et al. | 2023 | Action-conditioned AVDC predicts pixels. Table 4 reports Push-T perceptual distance .046 versus .007 for DINO-WM. |

#### Successors / Extensions

| Paper | Authors | Year | Relation |
|---|---|---|---|
| [SCALE: State-Calibrated Latent Embeddings for JEPA Planning in the Right Geometry](https://arxiv.org/abs/2608.16287) | Hu, Zheng and Wang | 2026 | Tests whether learned representations can recover DINO-WM's favorable distance geometry. |

---

### Bottom Line

Read this paper for the dual role of the encoder. It defines what the predictor must learn and what the planner considers success. The most informative replication pairs the global-token ablation with the masked-history ablation. Together they test whether the predictor knows where objects are and whether it can infer their motion without seeing the future.

[^1]: **CEM** — Cross-Entropy Method. See the [glossary](../../common/terms/).
[^2]: **MPC** — Model Predictive Control. See the [glossary](../../common/terms/).
