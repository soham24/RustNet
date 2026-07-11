# RustNet: A Neural Network Framework From Scratch: Blog Series

In this series, we're going to build a tiny deep-learning inference framework
in Rust with zero ML dependencies. Then we'll load real pretrained
MobileNetV2 weights, classify a photo of a dog, and match PyTorch's output to
the third decimal place.

| Part | Title |
|------|-------|
| 1 | [The Idea: Why Build a Neural Net Framework From Scratch?](part-01-the-idea.md) |
| 2 | [Tensors: The One Data Structure Everything Else Is Built On](part-02-tensors.md) |
| 3 | [Stealing Brains: Exporting Pretrained Weights From PyTorch](part-03-exporting-weights.md) |
| 4 | [The Loader: Parsing a Binary Weight File in Rust](part-04-the-loader.md) |
| 5 | [Convolution From Scratch: Stride, Padding, and Groups](part-05-convolution.md) |
| 6 | [The Supporting Cast: BatchNorm, ReLU6, Linear, Pooling](part-06-supporting-layers.md) |
| 7 | [Assembling MobileNetV2: Inverted Residuals and 262 Tensors](part-07-mobilenetv2.md) |
| 8 | [The Moment of Truth: Matching PyTorch Layer by Layer](part-08-matching-pytorch.md) |
| 9 | [From JPEG to "Samoyed": Preprocessing and the CLI](part-09-jpeg-to-samoyed.md) |
| 10 | [Lessons Learned: TDD for Math, Reviews, and What's Next](part-10-lessons-learned.md) |

**The result:** `rustnet classify dog.jpg` → `Samoyed 83.29%`, identical to
torchvision's pretrained MobileNetV2, from ~1,100 lines of hand-written Rust.

Repo layout referenced throughout: `rustnet/` (the framework),
`export/` (one-time Python weight exporter), `fixtures/` (PyTorch reference
data), `weights/` (the 14 MB weight file, gitignored).
