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

/// Runs layers in order, feeding each output to the next.
pub struct Sequential {
    pub layers: Vec<Box<dyn Layer>>,
}

impl Sequential {
    /// Run only the first `count` layers (for checkpoint comparisons).
    pub fn forward_prefix(&self, x: &Tensor, count: usize) -> Tensor {
        let mut y = x.clone();
        for layer in self.layers.iter().take(count) {
            y = layer.forward(&y);
        }
        y
    }
}

impl Layer for Sequential {
    fn forward(&self, x: &Tensor) -> Tensor {
        self.forward_prefix(x, self.layers.len())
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

    #[test]
    fn sequential_chains_and_prefixes() {
        let seq = Sequential { layers: vec![Box::new(ReLU6), Box::new(ReLU6)] };
        let x = Tensor::new(vec![-2.0, 8.0], vec![2]);
        assert_eq!(seq.forward(&x).data, vec![0.0, 6.0]);
        assert_eq!(seq.forward_prefix(&x, 0).data, vec![-2.0, 8.0]);
    }
}
