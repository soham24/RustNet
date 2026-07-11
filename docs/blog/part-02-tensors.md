# Part 2: Tensors: The One Data Structure Everything Else Is Built On

*RustNet series, part 2 of 10. [Series index](README.md).*

## What a tensor actually is

Let's start with the simplest definition. A tensor is a flat array of numbers
plus a shape that tells you how to interpret it. That's really all it is. A 224×224 RGB image is
150,528 floats. A convolution filter bank is a flat array too. "Multi-
dimensional" is a fiction we maintain with index arithmetic.

With that in mind, RustNet's core type is pretty straightforward:

```rust
/// Dense f32 tensor, row-major (last coordinate varies fastest). NCHW by convention.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
}
```

No generics over dtype, no strides, no views, no autograd. `f32` only,
because that's what the pretrained weights are. Inference only, so no
gradient bookkeeping. Every simplification here is a decision from part 1
paying rent.

## NCHW and row-major: the two conventions you must never mix up

Two conventions govern everything downstream, and getting either wrong
produces garbage that *looks* plausible:

**NCHW layout.** Image tensors are shaped `[batch, channels, height, width]`.
A batch of one RGB 224×224 image is `[1, 3, 224, 224]`. PyTorch uses NCHW;
TensorFlow historically used NHWC. Since my weights come from PyTorch, NCHW
it is, the weight tensors are laid out assuming it.

**Row-major ordering** (a.k.a. C order): the *last* index varies fastest in
memory. For shape `[2, 3]`, the flat layout is
`(0,0) (0,1) (0,2) (1,0) (1,1) (1,2)`. The general formula folds neatly:

```rust
fn index(&self, coords: &[usize]) -> usize {
    let mut idx = 0;
    for (dim, (&c, &s)) in coords.iter().zip(self.shape.iter()).enumerate() {
        assert!(c < s, "coordinate {c} out of bounds for dim {dim} (size {s})");
        idx = idx * s + c;
    }
    idx
}
```

That `idx = idx * s + c` line is Horner's method applied to array indexing,
the same trick as evaluating a polynomial. It's the single most load-bearing
line in the framework: every `get` and `set` in every layer routes through it.

## TDD from the first line

I wrote the tests before the implementation, and for a data structure this
small the tests basically *are* the specification:

```rust
#[test]
fn get_is_row_major() {
    // shape [2,3]: data index = row * 3 + col
    let t = Tensor::new(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], vec![2, 3]);
    assert_eq!(t.get(&[1, 2]), 5.0);
}

#[test]
#[should_panic]
fn new_panics_on_length_mismatch() {
    Tensor::new(vec![1.0, 2.0], vec![2, 3]); // 2 values can't fill 2×3
}
```

Note the second test. `Tensor::new` *refuses* to construct a tensor whose
data length doesn't match its shape's product. This "fail loud, fail early"
philosophy became the house style: every layer validates its input shape and
panics with a message naming the layer and both shapes. In a framework where
the failure mode is "the numbers are silently wrong," a loud panic is a gift.

Two more small methods earned their keep a hundred times over:

```rust
pub fn max_abs_diff(&self, other: &Tensor) -> f32   // largest |a-b| elementwise
pub fn mean_abs_diff(&self, other: &Tensor) -> f32  // average |a-b|
```

These are the comparison operators for the entire test suite: "my conv output
vs PyTorch's, `max_abs_diff < 1e-5`." Floating-point equality is meaningless;
bounded difference is everything.

## The detour: my machine had no Rust

A confession that belongs in a from-scratch story: when the first
`cargo test` ran, the answer was *"cargo: not found."* Truly from scratch.

Installing Rust on Windows turned out to have its own decision tree. Rustup's
default toolchain (`x86_64-pc-windows-msvc`) requires Microsoft's C++ build
tools, a multi-gigabyte Visual Studio component I didn't have. The
alternative GNU toolchain (`x86_64-pc-windows-gnu`) ships with a bundled
MinGW linker and is fully self-contained:

```
rustup-init.exe -y --default-host x86_64-pc-windows-gnu --profile minimal
```

Sixty seconds later: `rustc 1.96.1`, and all seven tensor tests green. (That
GNU-toolchain choice will come back to haunt me in part 8, Windows Defender
has *opinions* about freshly linked MinGW executables.)

## Where we are

~130 lines of Rust: a `Tensor` with `new`, `zeros`, `get`, `set`, and two
diff helpers, all bounds-checked, all tested. It looks almost too simple.
It's supposed to. Complexity budget is a real thing, and I'm about to spend
all of it on convolution.

But first, a network is nothing without its weights, and ours are locked
inside a PyTorch checkpoint.

*Next: [Part 3, Exporting Pretrained Weights From PyTorch](part-03-exporting-weights.md)*
