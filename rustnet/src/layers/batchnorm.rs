use crate::layers::Layer;
use crate::tensor::Tensor;

/// Inference-mode batch normalization over NCHW input, per-channel affine:
/// y = weight * (x - running_mean) / sqrt(running_var + eps) + bias
pub struct BatchNorm2d {
    pub weight: Tensor,
    pub bias: Tensor,
    pub running_mean: Tensor,
    pub running_var: Tensor,
    pub eps: f32,
}

impl Layer for BatchNorm2d {
    fn forward(&self, x: &Tensor) -> Tensor {
        assert_eq!(x.shape.len(), 4, "BatchNorm2d: expected 4-d NCHW input, got {:?}", x.shape);
        let (n, c, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
        assert_eq!(
            c,
            self.weight.shape[0],
            "BatchNorm2d: input has {c} channels, params have {}",
            self.weight.shape[0]
        );
        for (name, t) in [
            ("bias", &self.bias),
            ("running_mean", &self.running_mean),
            ("running_var", &self.running_var),
        ] {
            assert_eq!(
                t.data.len(),
                c,
                "BatchNorm2d: {name} has {} entries, expected {c}",
                t.data.len()
            );
        }
        let mut y = Tensor::zeros(&x.shape);
        for b in 0..n {
            for ch in 0..c {
                let scale = self.weight.data[ch] / (self.running_var.data[ch] + self.eps).sqrt();
                let shift = self.bias.data[ch] - self.running_mean.data[ch] * scale;
                for i in 0..h {
                    for j in 0..w {
                        y.set(&[b, ch, i, j], x.get(&[b, ch, i, j]) * scale + shift);
                    }
                }
            }
        }
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::Layer;
    use crate::tensor::Tensor;

    #[test]
    fn per_channel_affine() {
        // ch0: gamma=2, beta=1, mean=1, var=3, eps=1 -> scale=2/sqrt(4)=1, shift=0 -> y=x
        // ch1: gamma=3, beta=-1, mean=2, var=8, eps=1 -> scale=3/3=1, shift=-3 -> y=x-3
        let bn = BatchNorm2d {
            weight: Tensor::new(vec![2.0, 3.0], vec![2]),
            bias: Tensor::new(vec![1.0, -1.0], vec![2]),
            running_mean: Tensor::new(vec![1.0, 2.0], vec![2]),
            running_var: Tensor::new(vec![3.0, 8.0], vec![2]),
            eps: 1.0,
        };
        let x = Tensor::new(vec![3.0, 5.0, 3.0, 5.0], vec![1, 2, 1, 2]);
        let y = bn.forward(&x);
        assert_eq!(y.data, vec![3.0, 5.0, 0.0, 2.0]);
    }

    #[test]
    #[should_panic(expected = "BatchNorm2d")]
    fn panics_on_channel_mismatch() {
        let bn = BatchNorm2d {
            weight: Tensor::new(vec![1.0], vec![1]),
            bias: Tensor::new(vec![0.0], vec![1]),
            running_mean: Tensor::new(vec![0.0], vec![1]),
            running_var: Tensor::new(vec![1.0], vec![1]),
            eps: 1e-5,
        };
        bn.forward(&Tensor::zeros(&[1, 2, 1, 1]));
    }

    #[test]
    #[should_panic(expected = "BatchNorm2d")]
    fn panics_on_param_length_mismatch() {
        // weight matches the 2-channel input, but bias/mean/var have only 1 entry,
        // so only the param-length assert can fire.
        let bn = BatchNorm2d {
            weight: Tensor::new(vec![1.0, 1.0], vec![2]),
            bias: Tensor::new(vec![0.0], vec![1]),
            running_mean: Tensor::new(vec![0.0], vec![1]),
            running_var: Tensor::new(vec![1.0], vec![1]),
            eps: 1e-5,
        };
        bn.forward(&Tensor::zeros(&[1, 2, 1, 1]));
    }
}
