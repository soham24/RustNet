# Part 3: Stealing Brains: Exporting Pretrained Weights From PyTorch

*RustNet series, part 3 of 10. [Series index](README.md).*

## What "pretrained weights" physically are

Before we export anything, let's make "pretrained weights" less mysterious.
When you download a pretrained model, what actually arrives is a **state
dict**. This is just a flat dictionary that maps names to tensors.

```python
model = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
model.state_dict()
# {
#   'features.0.0.weight':      tensor of shape [32, 3, 3, 3],
#   'features.0.1.weight':      tensor of shape [32],
#   'features.0.1.bias':        tensor of shape [32],
#   'features.0.1.running_mean':tensor of shape [32],
#   ...
#   'classifier.1.weight':      tensor of shape [1000, 1280],
#   'classifier.1.bias':        tensor of shape [1000],
# }
```

The names encode the module tree (`features.0.0` = first submodule of the
first feature block), and 262 of these entries, about 3.5 million floats,
14 MB, are the entire "intelligence" of MobileNetV2. There is no code in a
checkpoint, no graph, no magic. Just named arrays. The architecture lives in
the code that consumes them, which will be *my* code.

## Designing a file format (it's easier than you think)

PyTorch checkpoints are Python pickles, a serialization format so tied to
Python semantics that parsing it in Rust is its own project. Instead, one
throwaway Python script converts the state dict into a format I can parse in
~50 lines of Rust. I called it `.rustnet`, and it's three sections:

```
[ 8 bytes ]  header length N, little-endian u64
[ N bytes ]  JSON: { "tensor.name": {"shape": [32,3,3,3], "offset": 0, "nbytes": 3456}, ... }
[ rest    ]  all tensor data, concatenated raw little-endian f32
```

If this looks like the `safetensors` format, yes, deliberately. The
JSON-header-plus-raw-blob design is the sweet spot: the header is trivially
parseable with any JSON library, and the payload needs zero parsing at all,
just slicing. The writer is 20 lines of Python:

```python
def save_rustnet(path, tensors):
    header, blobs, offset = {}, [], 0
    for name, t in tensors.items():
        arr = np.ascontiguousarray(t.detach().numpy().astype("<f4"))
        b = arr.tobytes()
        header[name] = {"shape": list(arr.shape), "offset": offset, "nbytes": len(b)}
        offset += len(b); blobs.append(b)
    hj = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj))); f.write(hj)
        for b in blobs: f.write(b)
```

Two details that would otherwise bite later: `ascontiguousarray` (PyTorch
tensors can be non-contiguous views; raw bytes of a view are garbage) and
`"<f4"` (force little-endian f32 regardless of platform).

One filter: I drop every `num_batches_tracked` entry, a training-time
counter batch norm keeps that means nothing at inference. 262 tensors remain.

## The masterstroke: export the answers, not just the weights

Here's the part I'd recommend to anyone doing a project like this. The
script exports **three kinds of files**, not one:

**1. The weights**, `weights/mobilenetv2.rustnet`, 14,178,179 bytes.

**2. Golden per-layer fixtures**, tiny random-input/expected-output pairs
for each operation, generated with a fixed seed:

```python
torch.manual_seed(0)
conv = torch.nn.Conv2d(3, 4, 3, stride=2, padding=1)
x = torch.randn(1, 3, 8, 8)
save: conv.input, conv.weight, conv.bias, conv.output   # ← PyTorch's answer
```

When I later write `Conv2d` in Rust, I don't have to wonder whether it
matches PyTorch, I feed it `conv.input` and `conv.weight` and demand my
output equals `conv.output` within 1e-5. Same for depthwise conv, batch
norm, and the linear layer. 17 small tensors, 4,648 bytes, committed to git.

**3. Whole-model reference activations.** The script downloads the classic
PyTorch-tutorial dog photo (a Samoyed), preprocesses it exactly as
torchvision would, then runs it through the model *capturing intermediate
outputs*:

```python
y = x
for i, m in enumerate(model.features):
    y = m(y)
    if i in (0, 3, 7, 18):
        save(f"features.{i}", y)      # checkpoint activations
logits = model.classifier(y.mean(dim=(2, 3)))
```

That's the `git bisect` oracle from part 1: the exact preprocessed input
tensor, the activations after blocks 0/3/7/18, and the final logits, 2.8 MB
of "here is precisely what a correct implementation produces at each stage."
It also writes `expected_top1.txt` containing the answer to the whole
project: `Samoyed`.

Plus one bonus: the 1000 ImageNet class names (`weights.meta["categories"]`)
written to a text file that the Rust binary will embed at compile time.

## A note on environment hygiene

PyTorch is a ~2 GB install, and my machine's only Python on PATH belonged to
another tool. Rule: never `pip install` into an environment you don't own.
One project-local venv (`py -3.13 -m venv .venv`, gitignored) keeps the
export step reproducible and the system clean. The weights file is
gitignored too (14 MB regenerable artifact); the small fixtures are
committed, because tests must run on a fresh clone.

The brains are extracted. Now Rust has to read them.

*Next: [Part 4, The Loader](part-04-the-loader.md)*
