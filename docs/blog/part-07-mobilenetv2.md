# Part 7: Assembling MobileNetV2: Inverted Residuals and 262 Tensors

*RustNet series, part 7 of 10. [Series index](README.md).*

## First, two containers

At this point, all our layers use the same `Layer` trait. That makes combining
them much easier than you might expect. We only need a small container:

```rust
pub struct Sequential { pub layers: Vec<Box<dyn Layer>> }

impl Sequential {
    pub fn forward_prefix(&self, x: &Tensor, count: usize) -> Tensor {
        let mut y = x.clone();
        for layer in self.layers.iter().take(count) { y = layer.forward(&y); }
        y
    }
}
```

`forward_prefix` looks like an odd extra, "run only the first *count*
layers", but it exists for one customer: part 8's checkpoint tests, which
need the network's state after block N. Design your internals for your
verification story.

## The inverted residual block, explained like a human

MobileNetV2's building block does three steps, **expand → filter →
compress**:

1. **Expand**: a 1×1 conv blows the channels up 6× (e.g. 24 → 144). 1×1
   convs are cheap channel-mixers, no spatial window at all.
2. **Depthwise filter**: a 3×3 *depthwise* conv (part 5's `groups = channels`
   trick) does the actual spatial looking, in the wide space, at 1/144th the
   cost of a normal conv.
3. **Project**: another 1×1 conv compresses back down (144 → 24). Crucially,
   there is **no activation function afterward**. ReLU in a narrow space
   destroys information (everything negative dies); the authors keep the
   narrow representation linear. That's the "linear bottleneck" in the
   paper's title.

Then, when the block's input and output have the same shape, the input is
**added** to the output, a residual connection, the trick that lets deep
networks train. "Inverted" because classic ResNet blocks go
wide→narrow→wide; this goes narrow→wide→narrow, with the skip connecting the
*narrow* ends.

```rust
impl Layer for InvertedResidual {
    fn forward(&self, x: &Tensor) -> Tensor {
        let mut y = self.conv.forward(x);
        if self.use_res {
            assert_eq!(y.shape, x.shape, "InvertedResidual: residual add shape mismatch …");
            for (o, i) in y.data.iter_mut().zip(x.data.iter()) { *o += *i; }
        }
        y
    }
}
```

(That assert was a review finding: `zip` on mismatched lengths silently
truncates instead of failing. The happy path never hits it, but "silently
computes the wrong thing" is the one failure mode this project exists to
avoid.)

## The whole architecture is seven rows

Every MobileNetV2 implementation on earth is generated from this table,
(expansion t, output channels c, repeats n, first-block stride s):

```rust
const CFG: [(usize, usize, usize, usize); 7] = [
    (1,  16, 1, 1), (6,  24, 2, 2), (6,  32, 3, 2), (6,  64, 4, 2),
    (6,  96, 3, 1), (6, 160, 3, 2), (6, 320, 1, 1),
];
```

Unrolled: a 3×3 stride-2 stem conv (3→32 channels), then 1+2+3+4+3+3+1 = 17
inverted-residual blocks marching 32→16→24→32→64→96→160→320 channels while
strides shrink 224² down to 7², then a 1×1 conv up to 1280 channels. 19
entries in `features`, then pool and the 1000-way classifier. A block gets a
residual only when `stride == 1 && in_c == out_c`, within a repeat group,
every block after the first.

## The real boss fight: naming

The builder's job is to hand each layer the right tensor from the 262 in the
checkpoint, *by name*. That means reproducing torchvision's module-path
naming *exactly*, including its most annoying quirk: blocks with an expand
conv and the one block without (the first, where t = 1) have **shifted
indices**:

```
with expansion:   conv.0.{0,1} = expand conv+bn   ← extra entry shifts everything
                  conv.1.{0,1} = depthwise conv+bn
                  conv.2       = project conv
                  conv.3       = project bn
without (t=1):    conv.0.{0,1} = depthwise conv+bn
                  conv.1       = project conv
                  conv.2       = project bn
```

Handled by one offset variable:

```rust
let mut i = 0;
if expand != 1 {
    layers.push(conv_bn_relu(w, &format!("{prefix}.conv.0"), in_c, hidden, 1, 1, 1));
    i = 1;
}
layers.push(conv_bn_relu(w, &format!("{prefix}.conv.{i}"),   hidden, hidden, 3, stride, hidden));
layers.push(project_conv (w, &format!("{prefix}.conv.{}", i + 1), …));
layers.push(batch_norm   (w, &format!("{prefix}.conv.{}", i + 2), out_c));
```

Here's where part 4's design decision cashes in. Because `Weights::get`
demands an expected shape with every fetch, **the builder cannot silently be
wrong**. Wrong prefix → "missing tensor 'features.3.conv.2.weight'". Wrong
channel arithmetic → "expected shape [144, 24, 1, 1], file has [96, 16, 1, 1]".
Constructing the model successfully means 262 name-and-shape assertions
passed, the architecture is provably consistent with the checkpoint before
a single pixel is processed.

```rust
pub fn mobilenet_v2(w: &Weights) -> MobileNetV2 {
    // stem, 17 blocks from CFG, head, classifier, ~40 lines total
}
```

It compiled. It constructed. All 262 tensors found their homes. Whether the
assembled machine actually *computes MobileNetV2*. That's a different
question, and answering it nearly broke me on an entirely non-mathematical
front.

*Next: [Part 8, The Moment of Truth](part-08-matching-pytorch.md)*
