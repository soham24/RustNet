use crate::layers::Layer;
use crate::tensor::Tensor;

/// Fully connected layer. Weight layout [out_features, in_features] (PyTorch),
/// so y = x · Wᵀ + b, mapping [N, in] -> [N, out].
pub struct Linear {
    pub weight: Tensor,
    pub bias: Tensor,
}

impl Layer for Linear {
    fn forward(&self, x: &Tensor) -> Tensor {
        assert_eq!(x.shape.len(), 2, "Linear: expected 2-d [N, in] input, got {:?}", x.shape);
        let (n, in_f) = (x.shape[0], x.shape[1]);
        let (out_f, w_in) = (self.weight.shape[0], self.weight.shape[1]);
        assert_eq!(in_f, w_in, "Linear: input has {in_f} features, weight expects {w_in}");
        assert_eq!(self.bias.data.len(), out_f, "Linear: bias has {} entries, expected {out_f}", self.bias.data.len());
        let mut y = Tensor::zeros(&[n, out_f]);
        for b in 0..n {
            for o in 0..out_f {
                let mut acc = self.bias.data[o];
                for i in 0..in_f {
                    acc += x.data[b * in_f + i] * self.weight.data[o * in_f + i];
                }
                y.data[b * out_f + o] = acc;
            }
        }
        y
    }
}

/// Mean over spatial dimensions: [N, C, H, W] -> [N, C].
pub struct GlobalAvgPool;

impl Layer for GlobalAvgPool {
    fn forward(&self, x: &Tensor) -> Tensor {
        assert_eq!(x.shape.len(), 4, "GlobalAvgPool: expected 4-d NCHW input, got {:?}", x.shape);
        let (n, c, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
        let mut y = Tensor::zeros(&[n, c]);
        for b in 0..n {
            for ch in 0..c {
                let mut sum = 0.0;
                for i in 0..h {
                    for j in 0..w {
                        sum += x.get(&[b, ch, i, j]);
                    }
                }
                y.data[b * c + ch] = sum / (h * w) as f32;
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
    fn linear_computes_x_wt_plus_b() {
        // W = [[1,2],[3,4],[5,6]] (out=3, in=2), b = [1,-1,0], x = [1,2]
        // y = [1+4+1, 3+8-1, 5+12+0] = [6, 10, 17]
        let lin = Linear {
            weight: Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]),
            bias: Tensor::new(vec![1.0, -1.0, 0.0], vec![3]),
        };
        let y = lin.forward(&Tensor::new(vec![1.0, 2.0], vec![1, 2]));
        assert_eq!(y.shape, vec![1, 3]);
        assert_eq!(y.data, vec![6.0, 10.0, 17.0]);
    }

    #[test]
    #[should_panic(expected = "Linear")]
    fn linear_panics_on_feature_mismatch() {
        let lin = Linear {
            weight: Tensor::new(vec![1.0, 2.0], vec![1, 2]),
            bias: Tensor::new(vec![0.0], vec![1]),
        };
        lin.forward(&Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]));
    }

    #[test]
    #[should_panic(expected = "Linear")]
    fn linear_panics_on_bias_length_mismatch() {
        let lin = Linear {
            weight: Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![3, 2]),
            bias: Tensor::new(vec![1.0, -1.0], vec![2]),  // Wrong length, should be 3
        };
        lin.forward(&Tensor::new(vec![1.0, 2.0], vec![1, 2]));
    }

    #[test]
    fn global_avg_pool_means_spatial_dims() {
        // ch0 = [1,2,3,4] -> 2.5, ch1 = [4,4,6,6] -> 5.0
        let x = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 4.0, 4.0, 6.0, 6.0], vec![1, 2, 2, 2]);
        let y = GlobalAvgPool.forward(&x);
        assert_eq!(y.shape, vec![1, 2]);
        assert_eq!(y.data, vec![2.5, 5.0]);
    }
}
