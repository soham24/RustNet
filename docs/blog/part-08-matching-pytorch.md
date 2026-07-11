# Part 8: The Moment of Truth: Matching PyTorch Layer by Layer

*RustNet series, part 8 of 10. [Series index](README.md).*

## The test that judges everything

Now we get to find out whether everything really works. The integration test
loads the real weights, builds the model, and feeds it the *exact*
preprocessed dog tensor that PyTorch saw in part 3. Then it compares the
activations at several checkpoints:

```rust
#[test]
#[ignore = "requires weights/mobilenetv2.rustnet: run export/export_weights.py first"]
fn mobilenetv2_matches_pytorch_checkpoints_and_logits() {
    let model = mobilenet_v2(&Weights::load(&root().join("weights/mobilenetv2.rustnet")));
    let r = Weights::load(&root().join("fixtures/dog_reference.rustnet"));
    let input = r.tensor("input");

    for (block, count) in [("features.0", 1), ("features.3", 4), ("features.7", 8)] {
        let y = model.features.forward_prefix(input, count);
        assert!(y.max_abs_diff(r.tensor(block)) < 1e-3, "{block} diverged");
    }
    let feats  = model.features.forward(input);
    assert!(feats.max_abs_diff(r.tensor("features.18")) < 1e-3);
    let logits = model.classifier.forward(&model.pool.forward(&feats));
    assert!(logits.max_abs_diff(r.tensor("logits")) < 2e-3);
}
```

The ladder structure is the debugging strategy: if `features.0` matches but
`features.3` doesn't, the bug lives in blocks 1–3. Sixty-two layers of
arithmetic sounds intimidating, but any failure now points to just a handful
of layers.

**Why tolerances at all?** My loops sum in a different *order* than
PyTorch's SIMD-blocked kernels, and f32 addition is not associative,
`(a+b)+c ≠ a+(b+c)` in floating point. Tiny rounding differences are
mathematically inevitable and accumulate slightly over 19 stages, hence
1e-3 for activations and 2e-3 for logits. What tolerances *don't* absorb is
any actual bug: a wrong stride or swapped weight layout produces differences
of 0.1–10, not 0.0001. There's a clean four-orders-of-magnitude gap between
"floating point being floating point" and "you made a mistake."

## The villain nobody expected: my antivirus

The test needs release mode, unoptimized Rust running seven nested loops
over 3.5 M weights takes tens of minutes. So: `cargo test --release`. And…

```
error: failed to run custom build command for `crossbeam-utils`
  %1 is not a valid Win32 application. (os error 193)
```

Corrupt build artifact (a previous build had been killed mid-write). Fine,
delete `target/release`, rebuild. And then the *real* error surfaced:

```
Operation did not complete successfully because the file contains
a virus or potentially unwanted software. (os error 225)
```

**Windows Defender was flagging my build scripts as malware.** Remember part
2's toolchain choice, the GNU/MinGW flavor of Rust? Defender's ML
heuristics are notoriously twitchy about freshly linked MinGW executables;
tiny unsigned just-compiled binaries pattern-match "packed malware
dropper" well enough to get quarantined *the instant the linker writes
them*. On the next attempt the linker couldn't even open its own output
file. Release builds were dead on this machine.

The fix is a lovely piece of build-system trivia. Debug builds had been
working all along, their build scripts were compiled days earlier and
already whitelisted. And Cargo compiles build scripts with a *separate*
profile that ignores your `opt-level` setting. So:

```toml
[profile.dev]
opt-level = 3   # optimized code, but reuses the already-blessed build scripts
```

`cargo test` now produces fully optimized numerics without linking any new
executables Defender hadn't already accepted. (An antivirus exclusion for
the project folder would also work, but that's a security posture change I
wasn't going to make casually, a Cargo profile is reversible and travels
with the repo.)

## The run

```
running 1 test
test mobilenetv2_matches_pytorch_checkpoints_and_logits ... ok

test result: ok. 1 passed; 0 failed; finished in 7.06s
```

Honestly? I'd budgeted a full day for this test failing. The ladder was
built expecting to climb it, first checkpoint wrong, dig into the stem,
fix, next checkpoint… It passed on the first executable attempt.

That's not luck, and it's worth being precise about why. Every failure this
test *could* have caught had already been caught earlier, cheaper:
convention mismatches by the per-layer golden fixtures (part 5–6), naming
and channel arithmetic by the shape-asserting loader (parts 4, 7),
mechanical slips by the hand-computed unit tests. The integration test had
nothing left to find. **Boring integration tests are the reward for
paranoid unit tests.**

Seven seconds to run the full network, ~300 ms of that per forward pass,
naive loops, zero SIMD, one thread. Modern CPUs are absurd.

The network thinks. But it still speaks tensor, 1000 raw scores. It needs
eyes (a real JPEG in) and a voice (a class name out).

*Next: [Part 9, From JPEG to "Samoyed"](part-09-jpeg-to-samoyed.md)*
