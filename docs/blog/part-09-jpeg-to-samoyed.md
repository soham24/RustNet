# Part 9: From JPEG to "Samoyed": Preprocessing and the CLI

*RustNet series, part 9 of 10. [Series index](README.md).*

## Preprocessing: the silent killer of ML deployments

We have a working network, but it still needs exactly the right input. A lot
of "the model works in the notebook but not in production" bugs come from
*preprocessing drift*, not from the model itself.
The network was trained on images prepared one exact way; feed it anything
else and accuracy quietly evaporates. The ImageNet liturgy, reproduced in
Rust:

```rust
pub fn preprocess(img: &DynamicImage) -> Tensor {
    // 1. resize SHORTER side to 256, preserving aspect ratio (bilinear)
    // 2. center-crop 224×224
    // 3. u8 [0,255] → f32 [0,1]
    // 4. per-channel normalize with ImageNet's mean/std
    let v = px[c] as f32 / 255.0;
    t.set(&[0, c, y, x], (v - MEAN[c]) / STD[c]);   // NCHW, channels-first
}

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD:  [f32; 3] = [0.229, 0.224, 0.225];
```

Those magic six numbers are the per-channel mean and standard deviation of
the entire ImageNet training set. Every torchvision model expects inputs
standardized by exactly them. Note also the layout flip hiding in that
`set` call: JPEGs decode as interleaved RGBRGBRGB… (HWC); the network wants
planar all-R-then-all-G-then-all-B (CHW).

## An honest lesson: two "bilinears" are not the same

Here's the subtle one. PIL's bilinear resize (what torchvision used to make
my reference tensor) and the Rust `image` crate's Triangle filter are both
"bilinear", and produce *slightly different pixels*. Different rounding,
different edge handling, possibly different gamma treatment. Neither is
wrong; "bilinear resize" is underspecified.

So the preprocessing test uses a deliberately different standard than the
model tests:

```rust
let mad = my_preprocess(dog_jpg).mean_abs_diff(pytorch_reference_input);
assert!(mad < 0.1);   // mean abs diff, NOT max, NOT 1e-5
```

Model math earns 1e-5 golden tests because it *can* be exact. Resize
can't, so the test asserts "statistically the same image" and lets the
end-to-end classification result be the real judge. Knowing *which standard
of equality each component deserves* turned out to be one of the project's
quieter lessons.

## Softmax and top-k: raw scores → probabilities

The network outputs 1000 raw logits. Softmax turns them into probabilities,
with the classic numerical-stability trick, subtract the max first, so the
biggest exponent is e⁰ = 1 rather than e^1000 = `inf` (and `inf/inf = NaN`,
which a unit test proves would otherwise happen):

```rust
let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
let exps: Vec<f32> = logits.iter().map(|v| (v - m).exp()).collect();
let sum: f32 = exps.iter().sum();
```

Then `top_k` sorts indices by probability, and the labels file from part 3
(embedded into the binary at compile time with `include_str!`, the binary
is self-contained) maps index → name. Index 258 is, of course, "Samoyed".

## The payoff

Thirty lines of `main.rs` glue it together. Parse the arguments, decode the
image, preprocess it, build the model, run the forward pass, apply softmax,
and print the result:

```
$ cargo run --manifest-path rustnet/Cargo.toml -- classify fixtures/dog.jpg

 83.29%  Samoyed
  9.68%  Pomeranian
  1.16%  keeshond
  0.87%  Great Pyrenees
  0.83%  Eskimo dog
```

Line one is the project's success criterion, met: torchvision's top answer,
from my convolutions. And look at lines 2–5, the runners-up aren't random,
they're *other white fluffy dogs*. Nothing in my code knows what "fluffy"
is; that structure lives entirely in the 14 MB of weights, and it survived
the trip through a homemade file format into hand-rolled Rust loops intact.
That ranking is more convincing than the percentage.

The final e2e test automates exactly this: preprocess the real JPEG, run the
real weights, assert top-1 equals the contents of `expected_top1.txt` that
the Python script recorded from PyTorch. The full pyramid now stands,
hand-computed unit tests → per-layer PyTorch goldens → whole-model
checkpoint test → real-photo classification. 45 tests, all green.

One part left: what I'd tell someone about to attempt this.

*Next: [Part 10, Lessons Learned](part-10-lessons-learned.md)*
