# Part 10: Lessons Learned: TDD for Math, Reviews, and What's Next

*RustNet series, part 10 of 10. [Series index](README.md).*

## Let's look at the final result

- ~1,100 lines of Rust across 9 source files; 3 dependencies, none of which
  do math.
- One ~130-line Python script, run once.
- 45 tests: 37 unit, 6 PyTorch golden, 2 whole-model e2e.
- Result: bit-for-bit-*semantically* identical to torchvision MobileNetV2,
  activations within 1e-3 at every checkpoint, logits within 2e-3, and
  `Samoyed 83.29%` on the dog photo.
- Wall-clock for a forward pass: ~300 ms of naive loops on one CPU core.

## What I would tell you before you try this

**1. Export the answers, not just the weights.** The single highest-leverage
decision was making the Python script dump *reference outputs at every
level*, per-layer golden fixtures, mid-network checkpoint activations, the
final logits, the expected label. It converted "does my framework work?"
from a philosophical question into a ladder of mechanical comparisons. If
you take one thing from this series, take this.

**2. TDD is *more* valuable for numerical code, not less.** The
conventional objection, "tests just restate the implementation", inverts
for math. A convolution's test (`input 1..9, kernel of ones → [[12,16],[24,28]]`)
is computable by hand and *independent of* the seven nested loops that
implement it. Write hand-computable cases per mechanism (one for stride, one
for padding, one for groups), then let PyTorch goldens catch the convention
mismatches your hand cases can't see. Design test inputs so expected outputs
are clean integers.

**3. Fail loud, name the failure.** Every layer asserts its input shapes
and panics with its own name and both shapes. The loader demands an expected
shape with every tensor fetch, turning model construction into a 262-point
integrity check. Total cost: maybe 40 lines. Payoff: in the entire
integration phase I never once debugged a bare `index out of bounds`. Every
failure introduced itself by name. In a domain where the default failure
mode is *silently wrong numbers*, loud precise crashes are the feature.

**4. Review every stage, even solo-scale projects.** Each task went through
a code review before the next began, and the reviews earned their keep with
findings I'd rationalized past: unvalidated slice bounds in the loader, a
residual add that would silently truncate on mismatched shapes (`zip`!),
parameter vectors indexed without length checks. None were live bugs; all
were latent ones. The pattern in every single case: *code that assumed its
inputs rather than checking them*. Reviews are how assumptions get audited.

**5. Budget for the environment, not just the code.** The two hardest
problems in this project involved zero mathematics: the machine had no Rust
toolchain (and no MSVC, forcing the MinGW flavor), and then Windows Defender
quarantined freshly linked MinGW build scripts, killing release builds
entirely (solved with `[profile.dev] opt-level = 3`, which reuses
already-whitelisted build scripts, part 8). "From scratch" includes the
scratch the machine provides.

**6. Scope is a superpower.** No autograd, no training, no dtype generics,
no SIMD, no graph engine, one model, f32 only. Every one of those "no"s was
decided in part 1, and every one held. The project fit in a week of evenings
*because* of what it refused to be.

## What the exercise actually demystified

The headline realization: **a state-of-the-art-ish vision model is seven
small ideas composed 19 times.** Sliding dot products, a per-channel affine,
a clamp, an add, an average, one matrix multiply, softmax. Everything else,
the 262 tensors, the expand/filter/compress choreography, the careful
strides, is *arrangement*, describable in a seven-row table. The
intelligence isn't in clever code. It's entirely in the weights; the code is
just a faithful courier.

And conversely: what frameworks earn their complexity *for*. The moment you
want training, you need autograd. The moment you want speed, you need
im2col/SIMD/tiling and the loops stop being readable. The moment you want
generality, you need a graph engine. I now understand precisely which
complexity buys what, because I built the version with none of it.

## Where to go from here

Each of these is a natural sequel, in rough order of effort:

- **Make it fast**: rewrite conv as im2col + matmul, add `rayon`
  parallelism, then SIMD. Measuring the naive→optimized gap (likely 50–100×)
  would make a great series of its own.
- **Second model**: MobileNetV3 needs only hard-swish and squeeze-excite
  blocks on top of the existing layers, a good test of whether the
  "framework" generalizes or was secretly a MobileNetV2 interpreter.
- **Quantization**: int8 inference is where ReLU6's [0,6] bound stops being
  trivia and becomes the design. The `.rustnet` format already has a place
  for a dtype field.
- **Real error handling**: replace panics with `Result` and see how the API
  feels.
- **Training**: the big one. Autograd over these same layers, a whole
  second framework hiding inside this one.

The repo is the companion to this series: `rustnet/` for the framework,
`export/` for the weight exporter, `fixtures/` for the test oracles. Clone
it, run `python export/export_weights.py`, then `cargo test -- --ignored`,
and watch your own CPU agree with PyTorch to three decimal places.

*Thanks for reading., [Series index](README.md)*
