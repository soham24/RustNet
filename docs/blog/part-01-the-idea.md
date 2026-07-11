# Part 1 — The Idea: Why Build a Neural Net Framework From Scratch?

*RustNet series, part 1 of 10. [Series index](README.md).*

## The itch

Every deep-learning tutorial starts the same way: `import torch`. Ten lines
later you have a working image classifier, and you understand *nothing* about
what just happened. The framework did the convolutions, the framework loaded
the weights, the framework normalized the image. You configured; it computed.

I wanted to flip that. The goal of this project: **build a neural network
inference framework from scratch — every multiplication hand-written — and
prove it works by loading real pretrained MobileNetV2 weights and correctly
classifying a photograph.**

Not train a network. Not approximate one. Load the *actual* 3.5-million-
parameter model that Google trained on ImageNet, run it through my own code,
and get the same answer PyTorch gets.

## Why this exact goal is a great learning target

"Build a neural net from scratch" usually means training a 3-layer MLP on
MNIST. That teaches backpropagation, but it hides the part I was curious
about: what does a *real, modern* CNN actually compute at inference time?

Targeting pretrained weights changes everything, because it gives you an
unforgiving oracle. If your convolution has an off-by-one in its padding, a
toy network still trains around it and you never notice. But pretrained
weights only produce the right answer if your math is **bit-for-bit
semantically identical** to the framework that trained them. Every detail
matters: the memory layout of a weight tensor, the epsilon inside batch
normalization, whether your resize rounds or truncates. There is no partial
credit — the dog is either a Samoyed or it isn't.

## The decisions, and why

Before writing code I pinned down five decisions:

**Language: Rust.** Fast enough to run a real CNN on a CPU without vector
libraries, strict enough that the compiler catches whole categories of
indexing mistakes, and — honestly — the folder was already named `RustNet`.

**Goal: learning exercise, not a product.** This shaped everything
downstream: naive readable loops instead of SIMD, panics instead of a
`Result`-based error taxonomy, clarity over speed everywhere.

**Model: MobileNetV2.** The Goldilocks choice. It's small (3.5 M parameters,
14 MB as f32), it's a genuinely modern architecture (depthwise-separable
convolutions, inverted residual blocks), and it needs only *seven* distinct
operations: convolution, batch norm, ReLU6, residual add, global average
pooling, a linear layer, and softmax. ResNet-50 would have been 4× the
compute for no new concepts; MobileNetV3 adds squeeze-excite and hard-swish
for little pedagogical gain.

**Weights: a one-time Python export script.** The official weight files come
as pickled PyTorch checkpoints — parsing Python's pickle format in Rust is a
project in itself and teaches nothing about neural nets. So one small Python
script converts the weights into a dead-simple binary format I designed
(part 3), and the Rust side stays 100 % from scratch.

**Dependencies: three, and none of them do math.** `image` (decoding JPEGs is
also not a neural-net lesson), `serde`/`serde_json` (parsing the weight-file
header). Everything numerical — every dot product, every convolution — is
hand-written.

## Defining "it works"

Vague success criteria kill projects like this. Mine were:

1. **Top-5 predictions match torchvision's MobileNetV2** on a test image.
2. **Final logits agree with PyTorch within ~1e-3** when fed the *identical*
   preprocessed input tensor (this isolates network math from image
   preprocessing).
3. **Intermediate activations verified against PyTorch** at several
   checkpoints inside the network, so a bug can be localized to a specific
   block instead of "somewhere in 19 layers."

Criterion 3 was the most important engineering decision in the whole project.
A CNN is a 19-stage pipeline; if you only compare the final output and it's
wrong, you know nothing. If you compare after stages 0, 3, 7, and 18, a
failure points at a 4-block window. It's `git bisect` for neural networks.

## The architecture of the project

Two components, one contract between them:

```
export/  (Python, run once)          rustnet/  (Rust, the actual project)
┌──────────────────────────┐         ┌────────────────────────────────┐
│ torchvision MobileNetV2  │         │ tensor.rs   — Tensor type      │
│  → weights → .rustnet    │ ──────▶ │ loader.rs   — parse .rustnet   │
│  → reference activations │         │ layers/     — conv, bn, ...    │
│  → golden test fixtures  │         │ model.rs    — MobileNetV2      │
└──────────────────────────┘         │ imagenet.rs — preprocessing    │
                                     │ main.rs     — classify CLI     │
                                     └────────────────────────────────┘
```

The Python side is a tooling convenience that runs once. The Rust side is
the framework. The `.rustnet` file format is the contract, and PyTorch's
reference outputs are the test oracle at every level: per-layer golden
fixtures, whole-model checkpoints, and the final classified label.

I also made one process decision that paid off more than any technical one:
**test-driven development, strictly, for every layer** — write the test with
hand-computed expected values first, watch it fail, then implement. When
you're writing math code, tests aren't bureaucracy; they're the only way to
know the math is right. More on how that played out in part 10.

Next up: the single data structure the whole framework rests on.

*Next: [Part 2 — Tensors](part-02-tensors.md)*
