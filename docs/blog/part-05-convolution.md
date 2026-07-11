# Part 5: Convolution From Scratch: Stride, Padding, and Groups

*RustNet series, part 5 of 10. [Series index](README.md).*

## The idea, without the mystique

Let's break convolution down before looking at the loops. A convolution slides
a small window of learned weights (a *kernel*, say 3×3)
across an image. At each position it multiplies the window's weights against
the pixels underneath, sums everything up, and writes one output number.
That's it. It is a dot product on a sliding window. Stack many kernels and you get
many output channels, each one a different learned "detector."

Here is the implementation's public shape. We'll go through what each setting
does right after the code:

```rust
pub struct Conv2d {
    pub weight: Tensor,        // [out_c, in_c/groups, kh, kw]
    pub bias: Option<Tensor>,  // [out_c], usually None in MobileNetV2
    pub stride: usize,         // step size of the sliding window
    pub padding: usize,        // zeros conceptually added around the border
    pub groups: usize,         // 1 = normal conv, in_c = depthwise
}
```

- **Stride** makes the window jump: stride 2 halves the output resolution.
  MobileNetV2 shrinks 224×224 down to 7×7 purely with strided convs. There
  is not a single pooling layer in the feature extractor.
- **Padding** adds a ring of zeros so a 3×3 kernel doesn't shrink the image
  by a pixel per side. The output size formula, which the code must honor
  exactly: `out = (in + 2·padding − kernel) / stride + 1`.
- **Groups** is the one that makes MobileNet *mobile*, more below.

## The whole thing is seven nested loops

Here's the heart of RustNet, unapologetically naive:

```rust
for b in 0..n {                          // batch
  for oc in 0..out_c {                   // output channel
    let g = oc / out_cpg;                // which group this channel belongs to
    for oy in 0..oh { for ox in 0..ow {  // output pixel
      let mut acc = bias_or_zero(oc);
      for ic in 0..in_cpg {              // input channels within the group
        let xc = g * in_cpg + ic;
        for ky in 0..kh { for kx in 0..kw {   // kernel window
          let iy = oy * stride + ky;
          if iy < padding || iy - padding >= h { continue; }  // zero-pad: skip
          let ix = ox * stride + kx;
          if ix < padding || ix - padding >= w { continue; }
          acc += x.get(&[b, xc, iy - padding, ix - padding])
               * weight.get(&[oc, ic, ky, kx]);
        }}
      }
      y.set(&[b, oc, oy, ox], acc);
    }}
  }
}
```

Two subtleties worth pointing at:

**Padding without materializing zeros.** Instead of building a padded copy of
the input, the loop computes coordinates in "padded space" and simply *skips*
positions that land in the zero ring, a zero contributes nothing to a sum.
The guard `iy < padding || iy - padding >= h` is carefully ordered:
`usize` is unsigned, so `iy - padding` would underflow if checked first.
Rust's short-circuit `||` makes the check safe.

**Grouped convolution.** With `groups = g`, the input channels are split into
g slices, the output channels into g slices, and slice *i* of the outputs
only sees slice *i* of the inputs. The routing is two lines:
`g = oc / out_cpg` and `xc = g * in_cpg + ic`. The payoff case is
**depthwise convolution**: set `groups = in_channels` and every input channel
gets its own private 3×3 filter. A regular 3×3 conv on 192 channels costs
192×192×9 multiplies per pixel; depthwise costs 192×9, **192× cheaper**.
MobileNet's entire thesis is "do the spatial filtering depthwise, then mix
channels with cheap 1×1 convs," and it all falls out of this one `groups`
parameter.

## Testing math: hand-computed first, PyTorch second

TDD on numerical code means you need expected values you *trust*. Level one:
cases small enough to do on paper. I computed these by hand before writing
the implementation:

```rust
// 3×3 input 1..9, 2×2 kernel of ones → [[1+2+4+5, 2+3+5+6], …] = [[12,16],[24,28]]
// 2×2 input [1,2,3,4], 3×3 ones kernel, pad 1 → every output = 10
// 4×4 input 1..16, 2×2 ones, stride 2 → [14, 22, 46, 54]
// groups=2, 1×1 kernels [2],[3] → channel 0 doubled, channel 1 tripled
```

Each test pins one *mechanism* (windowing, padding, stride, grouping) in
isolation. When a test fails, the failing mechanism is named by the test
name.

Level two: the golden fixtures from part 3. Random 8×8 input, a stride-2
pad-1 conv with PyTorch's own random weights, and PyTorch's actual output:

```rust
let y = conv.forward(w.tensor("conv.input"));
assert!(y.max_abs_diff(w.tensor("conv.output")) < 1e-5);
```

Hand tests prove *my math is what I think it is*; golden tests prove *my
math is what PyTorch's is*. You need both, the first localizes bugs, the
second catches convention mismatches (weight layout! index order!) that
hand-picked symmetric examples can silently miss.

The review pass added the now-standard hardening: assert the bias length
matches `out_c`, assert `out_c` divides evenly by `groups`, each with a
`Conv2d:`-labeled message and a `#[should_panic]` test.

Six unit tests + two golden tests green. The hardest 80 lines of the project
were done. Everything after this is arithmetic with better PR.

*Next: [Part 6, BatchNorm, ReLU6, Linear, Pooling](part-06-supporting-layers.md)*
