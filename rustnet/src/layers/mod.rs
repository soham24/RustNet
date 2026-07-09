mod conv;

pub use conv::Conv2d;

use crate::tensor::Tensor;

/// Inference-only layer: pure function from input tensor to output tensor.
pub trait Layer {
    fn forward(&self, x: &Tensor) -> Tensor;
}
