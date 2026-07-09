# RustNet: MobileNetV2 Inference From Scratch — Design

**Date:** 2026-07-09
**Status:** Approved

## Purpose

A learning exercise: build a minimal neural-network framework in Rust, with all
tensor math hand-written, capable of loading real pretrained MobileNetV2
(ImageNet) weights and classifying images correctly.

## Success Criteria

- Given a test image, RustNet's top-5 ImageNet predictions match torchvision's
  pretrained MobileNetV2.
- On the same preprocessed input tensor, final logits agree with PyTorch within
  ~1e-3 absolute tolerance.
- Per-layer outputs verified against PyTorch reference activations during
  development.

## Decisions

| Question | Decision |
|---|---|
| Language | Rust |
| Goal | Learning exercise (correctness over speed) |
| Model | MobileNetV2 (ImageNet, torchvision pretrained) |
| Weight source | One-time Python export script → simple custom binary format |
| Dependency policy | Minimal: `image` (decode JPEG/PNG), `serde_json` (header parsing); all math hand-written |
| Architecture | Small layer framework: `Tensor` + `Layer` trait + concrete layers |

## Components

### 1. `export/` — Python export tool (one-time)

A small script using torchvision:

- Downloads pretrained MobileNetV2 and walks its `state_dict`.
- Writes `weights/mobilenetv2.rustnet`: a custom binary format consisting of a
  JSON header (tensor names, shapes, dtype, byte offsets) followed by raw
  little-endian f32 tensor data. Safetensors-style, but our own.
- Dumps test fixtures:
  - A preprocessed input tensor for one known image (e.g., a cat photo).
  - Reference activations at selected layer checkpoints.
  - Final logits from PyTorch for that input.
  - Small per-layer golden cases (tiny random inputs + expected outputs) for
    unit-level verification of conv, depthwise conv, batchnorm, linear.

### 2. `rustnet/` — Rust crate (the framework)

Modules:

- **`tensor.rs`** — `Tensor`: `Vec<f32>` data + shape vector, NCHW layout.
  Indexing helpers, shape utilities. f32 only. No autograd.
- **`layers/`** — `Layer` trait with `fn forward(&self, x: &Tensor) -> Tensor`.
  Implementations:
  - `Conv2d` — supports stride, zero padding, and groups (covers regular,
    1×1 pointwise, and depthwise convolution), optional bias.
  - `BatchNorm2d` — inference form: per-channel affine `y = γ·(x−μ)/√(σ²+ε)+β`.
  - `ReLU6` — clamp(0, 6).
  - `Linear` — fully connected, with bias.
  - `GlobalAvgPool` — spatial mean per channel.
  All implemented as naive, readable loops. Clarity over speed.
- **`model.rs`** — `Sequential` container; `InvertedResidual` block
  (1×1 expand → 3×3 depthwise → 1×1 project, residual add when stride == 1 and
  in/out channels match); `mobilenet_v2()` builder assembling the full network
  (stem conv → 17 inverted-residual blocks → 1×1 conv → pool → classifier).
- **`loader.rs`** — parses `.rustnet` files: reads JSON header, validates
  shapes against the constructed model, fills layer parameters by tensor name.
- **`imagenet.rs`** — preprocessing (resize shorter side to 256, center-crop
  224×224, scale to [0,1], normalize with ImageNet mean/std) and the 1000
  class labels (embedded via `include_str!`).
- **`main.rs`** — CLI: `rustnet classify <image>` prints top-5 classes with
  softmax probabilities.

## Data Flow

```
JPEG → image crate → resize/crop/normalize → Tensor [1,3,224,224]
     → mobilenet_v2 forward (weights from .rustnet file)
     → logits [1,1000] → softmax → top-5 labels
```

## Testing Strategy

1. **Unit tests per layer** — tiny hand-computed cases (e.g., 3×3 conv on 4×4
   input, known batchnorm arithmetic).
2. **Golden tests per layer** — compare against PyTorch-generated fixtures
   from the export script.
3. **End-to-end on dumped input** — load real weights, feed the preprocessed
   input tensor exported from Python, assert logits match within 1e-3. This
   isolates network-math bugs from preprocessing differences.
4. **Full pipeline** — real JPEG in, correct top-1/top-5 labels out.
   Tolerance is looser here since image resize algorithms differ between
   Python and the `image` crate.

## Error Handling

- **Load time:** validate every expected tensor exists with the expected
  shape; errors name the offending tensor and both shapes.
- **Runtime:** each layer's `forward` checks input shape and panics with the
  layer name and actual vs. expected shapes. Acceptable for a learning tool.

## Non-Goals (YAGNI)

- No training or backprop.
- No other model architectures.
- No quantization, SIMD, threading, or GPU. Naive loops; a full inference may
  take seconds. Acceptable.
- No general graph engine — topology is hand-built in Rust.
