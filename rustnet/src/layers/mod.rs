mod batchnorm;
mod conv;
mod linear;

pub use batchnorm::BatchNorm2d;
pub use conv::Conv2d;
pub use linear::{GlobalAvgPool, Linear};

use crate::tensor::Tensor;

/// Inference-only layer: pure function from input tensor to output tensor.
pub trait Layer {
    fn forward(&self, x: &Tensor) -> Tensor;
}

/// min(max(x, 0), 6), elementwise.
pub struct ReLU6;

impl Layer for ReLU6 {
    fn forward(&self, x: &Tensor) -> Tensor {
        Tensor::new(
            x.data.iter().map(|v| v.clamp(0.0, 6.0)).collect(),
            x.shape.clone(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relu6_clamps() {
        let x = Tensor::new(vec![-1.0, 3.0, 7.0], vec![3]);
        assert_eq!(ReLU6.forward(&x).data, vec![0.0, 3.0, 6.0]);
    }
}
