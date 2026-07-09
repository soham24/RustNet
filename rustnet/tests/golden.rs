use std::path::{Path, PathBuf};

use rustnet::loader::Weights;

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
