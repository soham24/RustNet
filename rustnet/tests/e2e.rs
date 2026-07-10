use std::path::{Path, PathBuf};

use rustnet::layers::Layer;
use rustnet::loader::Weights;
use rustnet::model::mobilenet_v2;

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

#[test]
#[ignore = "requires weights/mobilenetv2.rustnet — run export/export_weights.py first"]
fn mobilenetv2_matches_pytorch_checkpoints_and_logits() {
    let w = Weights::load(&root().join("weights/mobilenetv2.rustnet"));
    let model = mobilenet_v2(&w);
    let r = Weights::load(&root().join("fixtures/dog_reference.rustnet"));
    let input = r.tensor("input");

    // features.N output = forward through the first N+1 Sequential entries
    for (block, count) in [("features.0", 1usize), ("features.3", 4), ("features.7", 8)] {
        let y = model.features.forward_prefix(input, count);
        let diff = y.max_abs_diff(r.tensor(block));
        assert!(diff < 1e-3, "{block}: max abs diff {diff}");
    }

    let feats = model.features.forward(input);
    let diff = feats.max_abs_diff(r.tensor("features.18"));
    assert!(diff < 1e-3, "features.18: max abs diff {diff}");

    let logits = model.classifier.forward(&model.pool.forward(&feats));
    let diff = logits.max_abs_diff(r.tensor("logits"));
    assert!(diff < 2e-3, "logits: max abs diff {diff}");
}
