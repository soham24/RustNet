# Part 4: The Loader: Parsing a Binary Weight File in Rust

*RustNet series, part 4 of 10. [Series index](README.md).*

## Fifty lines to read a brain

Now that we have a `.rustnet` file, we need to read it from Rust. I designed
the format in part 3 to be easy to parse, so the whole loader fits in one
small file:

```rust
pub struct Weights {
    tensors: HashMap<String, Tensor>,
}

pub fn from_bytes(bytes: &[u8]) -> Weights {
    let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let header: HashMap<String, TensorMeta> =
        serde_json::from_slice(&bytes[8..8 + header_len]).expect("invalid header");
    let data = &bytes[8 + header_len..];
    let mut tensors = HashMap::new();
    for (name, meta) in header {
        let raw = &data[meta.offset..meta.offset + meta.nbytes];
        let values: Vec<f32> = raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        tensors.insert(name, Tensor::new(values, meta.shape));
    }
    Weights { tensors }
}
```

`chunks_exact(4)` + `f32::from_le_bytes` is the idiomatic Rust way to
reinterpret a byte stream as floats without `unsafe`. Each tensor's byte
count is cross-checked against its shape's product before `Tensor::new`
even runs.

## The API decision that shaped the whole builder

The interesting design choice isn't the parsing, it's the *accessor*:

```rust
/// Fetch a tensor by name, asserting its shape.
pub fn get(&self, name: &str, shape: &[usize]) -> Tensor {
    let t = self.tensor(name);   // panics: "missing tensor 'features.3.conv.0.0.weight'"
    assert_eq!(t.shape, shape,
        "tensor '{name}': expected shape {shape:?}, file has {:?}", t.shape);
    t.clone()
}
```

Callers must state the shape they *expect*. This turns weight loading into a
262-point integrity check of my future MobileNetV2 builder: if I
mis-calculate any block's channel count, stride bookkeeping, or naming
prefix, the model fails to *construct*, with a message naming the exact
tensor, rather than running with wrong weights and producing subtly bad
probabilities. In part 7, this one assert catches architecture bugs before a
single multiplication happens.

(Yes, `get` clones. Model construction copies 14 MB once. For an inference
tool that then does billions of multiply-adds, this is nothing, and it kept
lifetimes out of the API.)

## Testing a binary parser without binary files

Neat TDD trick: the unit tests build a valid `.rustnet` file *in memory*,
byte by byte, so the parser's tests need no fixtures at all:

```rust
fn tiny_file() -> Vec<u8> {
    let header = br#"{"a":{"shape":[2,2],"offset":0,"nbytes":16},
                      "b":{"shape":[3],"offset":16,"nbytes":12}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0] {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}
```

Then one integration test opens the *real* `fixtures/golden.rustnet` from
part 3 and checks known shapes, proving the Python writer and the Rust
reader actually agree on the format, not just that each is self-consistent.

## The code review that made it honest

This project ran with a code review after every stage, and the loader review
produced the first real finding. My original code sliced with
untrusted values straight from the file:

```rust
let raw = &data[meta.offset..meta.offset + meta.nbytes];   // 😬
```

Feed it a corrupt file, a `header_len` bigger than the file, an `offset`
past the data section, and it panics with Rust's generic
`range end index 999 out of range for slice of length 28`. Memory-safe, yes
(this is Rust's whole pitch: the worst case is a clean panic, not a buffer
overread). But it violates my own spec, which promised errors that *name the
offending tensor*. The fix:

```rust
assert!(8 + header_len <= bytes.len(),
    "rustnet header length {header_len} exceeds file size {}", bytes.len());
assert!(meta.offset + meta.nbytes <= data.len(),
    "tensor '{name}': data range {}..{} exceeds data section length {}",
    meta.offset, meta.offset + meta.nbytes, data.len());
```

…with two new tests that construct deliberately corrupt files and assert the
panic message contains the tensor name. Small thing? Sure. But this
"validate before you slice, name what failed" pattern got copied into every
layer that came after, and it turned every future debugging session from
*"index out of bounds somewhere"* into *"BatchNorm2d: running_var has 16
entries, expected 32."* Error messages are a user interface; mine's users
were future-me at 1 a.m.

Loader done: 262 named tensors in a `HashMap`, every byte accounted for.
Time for the main event.

*Next: [Part 5, Convolution From Scratch](part-05-convolution.md)*
