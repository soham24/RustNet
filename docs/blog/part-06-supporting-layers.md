# Part 6: The Supporting Cast: BatchNorm, ReLU6, Linear, Pooling

*RustNet series, part 6 of 10. [Series index](README.md).*

We have convolution working, but we still need four more operations before
the network can make predictions. Let's take them one at a time. Each one is
small, but each one handles an important part of the model.

## BatchNorm: terrifying in training, trivial at inference

Batch normalization can look intimidating because of running statistics,
momentum, and train/eval mode bugs. The good news is that all of that is
*training-time* machinery. At inference,
batch norm collapses into something almost embarrassing: a per-channel
linear function using four frozen vectors from the checkpoint
(`weight` γ, `bias` β, `running_mean` μ, `running_var` σ²):

```
y = γ · (x − μ) / √(σ² + ε) + β
```

And since γ, μ, σ², β are all constants now, you can pre-fold them:

```rust
for ch in 0..c {
    let scale = self.weight.data[ch] / (self.running_var.data[ch] + self.eps).sqrt();
    let shift = self.bias.data[ch] - self.running_mean.data[ch] * scale;
    // every pixel in this channel: y = x * scale + shift
}
```

One multiply and one add per pixel. (Real inference engines go one step
further and fold `scale`/`shift` into the preceding conv's weights, I kept
BatchNorm as its own layer because seeing it explicitly was the point.)

The detail that actually matters: **ε = 1e-5**, PyTorch's default, sitting
inside that square root to avoid dividing by zero. Use a different epsilon
and every activation in the network drifts slightly, a bug you'd never find
by staring at code, and exactly the kind of thing the golden-fixture test
catches instantly. My hand-computed unit test picked values where the
arithmetic comes out clean (σ²+ε = 4, √ = 2) so the expected outputs are
exact integers, a trick worth stealing: *design test inputs so the expected
outputs are computable in your head.*

## ReLU6: the whole layer is one line

```rust
x.data.iter().map(|v| v.clamp(0.0, 6.0)).collect()
```

ReLU6 is ReLU with a ceiling at 6. Why 6? MobileNet was designed for mobile
deployment with low-precision arithmetic, bounding activations to [0, 6]
means they quantize well to 8 bits. For my f32 implementation the cap is
just faithfulness to the checkpoint: the weights were trained expecting it.

## GlobalAvgPool: the bridge from "where" to "what"

After the feature extractor, the tensor is `[1, 1280, 7, 7]`, 1280 feature
maps at 7×7 spatial resolution. Classification doesn't care *where* in the
image the fur texture fired, only *how much*. So: average each 7×7 map to a
single number.

```rust
// [N, C, H, W] → [N, C]: the spatial mean per channel
y.data[b * c + ch] = sum_over_hw / (h * w) as f32;
```

That one operation deletes the spatial dimensions entirely, and it's why
MobileNetV2 has no giant flatten-into-dense layer like old VGG-style nets:
1280 numbers go into the classifier, not 62,720.

## Linear: one matrix multiply, one layout gotcha

The classifier head is a single fully-connected layer:
`y = x·Wᵀ + b`, mapping 1280 features to 1000 class scores.

The gotcha is that transpose. PyTorch stores `Linear` weights as
**[out_features, in_features]**, `[1000, 1280]`, so row *o* of the matrix
is the weight vector of output neuron *o*. With row-major flat data the
indexing is:

```rust
for o in 0..out_f {
    let mut acc = self.bias.data[o];
    for i in 0..in_f {
        acc += x.data[b * in_f + i] * self.weight.data[o * in_f + i];
    }
    y.data[b * out_f + o] = acc;
}
```

Get the layout backwards and you're multiplying by the transpose of what you
think, with a *square* test matrix you might not even notice. My hand test
uses a deliberately non-square 3×2 weight so a transposition can't hide, and
the golden test (`[5,10]` weight, PyTorch's output, 1e-5) seals it.

## The pattern that emerged

By the fourth layer, every module followed the same rhythm, almost
mechanically:

1. A struct holding `Tensor` parameters, implementing
   `Layer::forward(&self, x: &Tensor) -> Tensor`.
2. Shape asserts at the top of `forward`, panicking with the layer's name
   and both shapes (`"Linear: input has 512 features, weight expects 1280"`).
3. Hand-computed unit tests + a PyTorch golden test at 1e-5.
4. A `#[should_panic(expected = "LayerName")]` test proving the validation
   actually fires.

The per-stage code review kept me honest on point 2, twice it flagged
parameter vectors I'd left unchecked (BatchNorm's μ/σ²/β lengths, Linear's
bias). Individually trivial; collectively they're why part 8's integration
debugging never once ended in a bare `index out of bounds`.

Layer inventory complete: Conv2d, BatchNorm2d, ReLU6, Linear, GlobalAvgPool, 36 tests green. Now to assemble 19 stages of them into an actual brain.

*Next: [Part 7, Assembling MobileNetV2](part-07-mobilenetv2.md)*
