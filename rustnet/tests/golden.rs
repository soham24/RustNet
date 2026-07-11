use std::path::{Path, PathBuf};

use rustnet::loader::Weights;
use rustnet::layers::{BatchNorm2d, Conv2d, Layer, Linear};
use rustnet::imagenet::preprocess;

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../fixtures")
}

#[test]
fn golden_fixture_loads() {
    let w = Weights::load(&fixtures().join("golden.rustnet"));
    assert_eq!(w.tensor("conv.input").shape, vec![1, 3, 8, 8]);
    assert_eq!(w.tensor("conv.weight").shape, vec![4, 3, 3, 3]);
    assert_eq!(w.tensor("linear.output").shape, vec![2, 5]);
}

#[test]
fn conv2d_matches_pytorch() {
    let w = Weights::load(&fixtures().join("golden.rustnet"));
    let conv = Conv2d {
        weight: w.get("conv.weight", &[4, 3, 3, 3]),
        bias: Some(w.get("conv.bias", &[4])),
        stride: 2,
        padding: 1,
        groups: 1,
    };
    let y = conv.forward(w.tensor("conv.input"));
    assert!(y.max_abs_diff(w.tensor("conv.output")) < 1e-5);
}

#[test]
fn depthwise_conv2d_matches_pytorch() {
    let w = Weights::load(&fixtures().join("golden.rustnet"));
    let conv = Conv2d {
        weight: w.get("dw.weight", &[4, 1, 3, 3]),
        bias: None,
        stride: 1,
        padding: 1,
        groups: 4,
    };
    let y = conv.forward(w.tensor("dw.input"));
    assert!(y.max_abs_diff(w.tensor("dw.output")) < 1e-5);
}

#[test]
fn batchnorm2d_matches_pytorch() {
    let w = Weights::load(&fixtures().join("golden.rustnet"));
    let bn = BatchNorm2d {
        weight: w.get("bn.weight", &[3]),
        bias: w.get("bn.bias", &[3]),
        running_mean: w.get("bn.mean", &[3]),
        running_var: w.get("bn.var", &[3]),
        eps: 1e-5,
    };
    let y = bn.forward(w.tensor("bn.input"));
    assert!(y.max_abs_diff(w.tensor("bn.output")) < 1e-5);
}

#[test]
fn linear_matches_pytorch() {
    let w = Weights::load(&fixtures().join("golden.rustnet"));
    let lin = Linear {
        weight: w.get("linear.weight", &[5, 10]),
        bias: w.get("linear.bias", &[5]),
    };
    let y = lin.forward(w.tensor("linear.input"));
    assert!(y.max_abs_diff(w.tensor("linear.output")) < 1e-5);
}

#[test]
fn preprocess_close_to_pytorch_reference() {
    // PIL bilinear != image-crate Triangle exactly; require closeness on average only.
    let img = image::open(fixtures().join("dog.jpg")).expect("fixtures/dog.jpg missing");
    let t = preprocess(&img);
    let r = Weights::load(&fixtures().join("dog_reference.rustnet"));
    let reference = r.tensor("input");
    assert_eq!(t.shape, reference.shape);
    let mad = t.mean_abs_diff(reference);
    assert!(mad < 0.1, "mean abs diff vs PyTorch preprocessing: {mad}");
}
