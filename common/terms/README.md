# Glossary

Shared abbreviation reference for all paper notes. See individual notes for paper-specific context.

## Terms needs footnote
| Term | Expansion | Brief Definition |
|------|-----------|-----------------|
| W4A8 | Weight 4-bit, Activation 8-bit | In quantization, weights are stored in 4-bit and activations (intermediate tensors) are stored in 8-bit. Note that "activation" here means the output of a neural-network layer, which is different from an activation function (e.g., ReLU). |
| AP | Average Precision | Area under the precision-recall curve; COCO reports mean AP averaged over IoU thresholds 0.5:0.95 and object scales. |
| BA | Bundle Adjustment | Joint non-linear optimization of camera poses and 3D point positions to minimize reprojection error. |
| Beam search | — | Decoding strategy that keeps the top-k highest-probability partial sequences (the "beam") at each step, expanding each and retaining the best k, to approximate the most likely full output instead of greedily taking one token. |
| BEV | Bird's-Eye-View | Top-down 2D representation of a scene in the ego-vehicle ground plane; the standard coordinate frame for autonomous-driving perception fused across sensors and consumed by planning. |
| CEM | Cross-Entropy Method | Refit a sampling distribution to the best candidates at each iteration. |
| CoT | Chain-of-Thought | Prompting/generation scheme where a model produces intermediate reasoning steps before its final answer, improving performance on multi-step tasks. |
| DeformAttn | Deformable Attention | Sparse attention (Deformable DETR, ICLR 2021) where each query predicts a small set of K sampling offsets around a reference point plus K softmax weights, then bilinearly samples the value feature map at those K points and takes a weighted sum — O(K) cost independent of feature-map size. See [DeformAttn.py](DeformAttn.py) for a minimal implementation. |
| DETR | DEtection TRansformer | End-to-end object detector that treats detection as set prediction, using a transformer and bipartite (Hungarian) matching to remove hand-crafted components like NMS. |
| DPT | Dense Prediction Transformer | Decoder head that fuses multi-scale ViT features through progressive convolutional upsampling to full resolution. |
| FFN | Feed-Forward Network | Two-layer MLP sublayer inside each transformer block; applied per-token after attention. |
| FPN | Feature Pyramid Network | Detector neck that builds a multi-scale feature pyramid via a top-down pathway with lateral connections, so both high- and low-resolution semantic features are available for prediction. |
| HBM | High-Bandwidth Memory | Stacked DRAM on the accelerator package (e.g., GPU VRAM); autoregressive LLM decoding is bottlenecked by moving model weights from HBM to on-chip cache each step, not by arithmetic. |
| InfoNCE | Information Noise-Contrastive Estimation | Contrastive loss that maximises mutual information between matched pairs by pulling them together and pushing unmatched pairs apart. |
| IoU | Intersection over Union | Overlap ratio between predicted and ground-truth boxes (area of intersection / area of union); the standard localization metric and matching criterion in detection. |
| KV cache | Key-Value cache | Cached attention key/value vectors of all previously processed tokens, reused at every autoregressive decoding step so past tokens need not be recomputed; grows linearly with sequence length and dominates LLM inference memory. |
| LoRA | Low-Rank Adaptation | Parameter-efficient fine-tuning that freezes the base weights and learns a low-rank update $\Delta W = BA$ per weight matrix; QLoRA adds 4-bit quantization of the frozen base to cut memory further. |
| LPIPS | Learned Perceptual Image Patch Similarity | Perceptual image-distance metric computed from differences between deep-network features; lower values indicate closer perceptual similarity. |
| MoE | Mixture of Experts | Architecture where a learned router activates only a few expert FFN sublayers per token, decoupling total parameter count from per-token compute (e.g., Mixtral). |
| MOT | Multi-Object Tracking | Perception task of detecting objects and maintaining a consistent identity for each across frames; nuScenes reports AMOTA/AMOTP and ID-switches (IDS). |
| MPC | Model Predictive Control | Optimize a finite action horizon, execute a prefix and replan from fresh observations. |
| MTL | Multi-Task Learning | Training one shared model on several tasks at once (usually a shared backbone with per-task heads); can share useful features but risks "negative transfer" between conflicting tasks. |
| MVS | Multi-View Stereo | Dense 3D reconstruction from multiple calibrated images by finding per-pixel depth via multi-view photo-consistency. |
| NDS | nuScenes Detection Score | Composite 3D-detection metric of the nuScenes benchmark combining mAP with five true-positive error terms (translation, scale, orientation, velocity, attribute); higher is better. |
| NMS | Non-Maximum Suppression | Post-processing step that removes duplicate detections by greedily keeping the highest-scoring box and suppressing overlapping boxes above an IoU threshold. |
| NVS | Novel View Synthesis | Task of rendering a scene from a viewpoint not present in the input images. |
| PAN | Path Aggregation Network | Detector neck that augments an FPN with an extra bottom-up path so low-level localization features reach the top layers faster (PANet, CVPR 2018); the standard neck design in YOLO-family detectors. |
| Parallel sampling | — | Decoding strategy that generates multiple independent output sequences from the same input prompt (e.g., to offer the user candidates or for self-consistency); the shared prompt lets the samples reuse its KV cache. |
| PPL | Perplexity | Exponential of the average per-token negative log-likelihood; the standard language-modeling quality metric (lower is better). |
| PSNR | Peak Signal-to-Noise Ratio | Logarithmic reconstruction-quality metric derived from mean squared error; higher values indicate closer pixel-level agreement. |
| PTQ | Post-Training Quantization | Compressing a trained model's weights (and possibly activations) to low bit-width without retraining, typically using only a small calibration set. |
| QAT | Quantization-Aware Training | Training or fine-tuning with simulated quantization in the loop so weights adapt to the quantized representation; more accurate but far more expensive than PTQ. |
| RLHF | Reinforcement Learning from Human Feedback | Post-training that fine-tunes an LLM against a reward model learned from human preference comparisons (e.g., via PPO); shifts the model's output distribution away from the pretraining/SFT data. |
| RTN | Round-To-Nearest | Simplest PTQ baseline: scale weights per group/channel and round each to the nearest quantization grid point, with no calibration-based error compensation. |
| SFT | Supervised Fine-Tuning | Fine-tuning a pretrained LLM on curated instruction/response (or chat) pairs with the standard next-token loss; the usual stage before RLHF. |
| SLAM | Simultaneous Localization and Mapping | Problem of building a map of an unknown environment while tracking an agent's position within it in real time. |
| Speculative decoding | — | LLM inference acceleration where a cheap draft model proposes several future tokens that the large target model verifies in one parallel forward pass; accepted tokens (via rejection sampling) preserve the target's output distribution, turning many sequential steps into few parallel ones. |
| SSIM | Structural Similarity Index Measure | Image-quality metric comparing luminance, contrast, and structure; higher values indicate greater structural similarity. |
| VLA | Vision-Language-Action model | Robot policy that takes image observations + natural-language instructions as input and outputs low-level actions (e.g., RT-2, OpenVLA). |
| VLM | Vision-Language Model | Model trained on image-text pairs to align visual and language representations (e.g., CLIP, LLaVA, GPT-4V). |
| VQA | Visual Question Answering | Task in which a model answers natural-language questions about visual input; driving variants test scene, object, spatial, and decision understanding. |

## Commonly-used Terms
| Term | Expansion | Brief Definition |
|------|-----------|-----------------|
| 3DGS | 3D Gaussian Splatting | Scene representation using millions of anisotropic 3D Gaussians optimized for novel-view synthesis. |
| CLIP | Contrastive Language-Image Pre-training | OpenAI model trained to align image and text embeddings via contrastive loss on 400M image-text pairs. |
| COLMAP | — | Widely-used open-source SfM + MVS pipeline (Schönberger & Frahm, CVPR 2016). |
| EMA | Exponential Moving Average | Weight update rule for teacher networks: θ_T ← m·θ_T + (1−m)·θ_S; keeps teacher a slow-moving ensemble of the student. |
| FLOPs | Floating Point Operations | Hardware-agnostic measure of computation cost (multiply-adds). |
| FoV | Field of View | Angular extent of the scene visible to a camera; determined by focal length and sensor size. |
| LLM | Large Language Model | Transformer-based model trained on large text corpora for general language understanding and generation (e.g., GPT-4, LLaMA). |
| MLP | Multi-Layer Perceptron | Fully-connected feedforward neural network. |
| NeRF | Neural Radiance Fields | Implicit scene representation as a continuous function (MLP or hash grid) mapping 3D position + view direction to color and density. |
| SfM | Structure from Motion | Pipeline that estimates 3D scene structure and camera poses from unordered 2D images via feature matching and bundle adjustment. |
| ViT | Vision Transformer | Transformer architecture applied to sequences of flattened image patches (Dosovitskiy et al., ICLR 2021). |
