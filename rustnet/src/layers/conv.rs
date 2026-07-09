use crate::layers::Layer;
use crate::tensor::Tensor;

/// 2D convolution over NCHW input. Weight layout [out_c, in_c/groups, kh, kw].
/// groups == in_c gives depthwise convolution. Zero padding.
pub struct Conv2d {
    pub weight: Tensor,
    pub bias: Option<Tensor>,
    pub stride: usize,
    pub padding: usize,
    pub groups: usize,
}

impl Layer for Conv2d {
    fn forward(&self, x: &Tensor) -> Tensor {
        assert_eq!(x.shape.len(), 4, "Conv2d: expected 4-d NCHW input, got {:?}", x.shape);
        let (n, in_c, h, w) = (x.shape[0], x.shape[1], x.shape[2], x.shape[3]);
        let out_c = self.weight.shape[0];
        let in_cpg = self.weight.shape[1]; // input channels per group
        let (kh, kw) = (self.weight.shape[2], self.weight.shape[3]);
        assert_eq!(
            in_c,
            in_cpg * self.groups,
            "Conv2d: input has {in_c} channels but weight {:?} with groups={} expects {}",
            self.weight.shape,
            self.groups,
            in_cpg * self.groups
        );
        if let Some(bias) = &self.bias {
            assert_eq!(
                bias.data.len(),
                out_c,
                "Conv2d: bias has {} entries but weight has {out_c} output channels",
                bias.data.len()
            );
        }
        assert_eq!(
            out_c % self.groups,
            0,
            "Conv2d: output channels {out_c} not divisible by groups {}",
            self.groups
        );
        let out_cpg = out_c / self.groups; // output channels per group
        let oh = (h + 2 * self.padding - kh) / self.stride + 1;
        let ow = (w + 2 * self.padding - kw) / self.stride + 1;
        let mut y = Tensor::zeros(&[n, out_c, oh, ow]);
        for b in 0..n {
            for oc in 0..out_c {
                let g = oc / out_cpg;
                for oy in 0..oh {
                    for ox in 0..ow {
                        let mut acc = match &self.bias {
                            Some(bias) => bias.data[oc],
                            None => 0.0,
                        };
                        for ic in 0..in_cpg {
                            let xc = g * in_cpg + ic;
                            for ky in 0..kh {
                                let iy = oy * self.stride + ky;
                                if iy < self.padding || iy - self.padding >= h {
                                    continue; // zero padding contributes nothing
                                }
                                for kx in 0..kw {
                                    let ix = ox * self.stride + kx;
                                    if ix < self.padding || ix - self.padding >= w {
                                        continue;
                                    }
                                    acc += x.get(&[b, xc, iy - self.padding, ix - self.padding])
                                        * self.weight.get(&[oc, ic, ky, kx]);
                                }
                            }
                        }
                        y.set(&[b, oc, oy, ox], acc);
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

    fn conv(weight: Tensor, bias: Option<Tensor>, stride: usize, padding: usize, groups: usize) -> Conv2d {
        Conv2d { weight, bias, stride, padding, groups }
    }

    #[test]
    fn basic_3x3_input_2x2_kernel() {
        // input 3x3 = 1..9, kernel 2x2 of ones -> [[12,16],[24,28]]
        let x = Tensor::new((1..=9).map(|v| v as f32).collect(), vec![1, 1, 3, 3]);
        let w = Tensor::new(vec![1.0; 4], vec![1, 1, 2, 2]);
        let y = conv(w, None, 1, 0, 1).forward(&x);
        assert_eq!(y.shape, vec![1, 1, 2, 2]);
        assert_eq!(y.data, vec![12.0, 16.0, 24.0, 28.0]);
    }

    #[test]
    fn padding_pads_with_zeros() {
        // input 2x2 = [1,2,3,4], 3x3 ones kernel, pad 1 -> every output = 10
        let x = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![1, 1, 2, 2]);
        let w = Tensor::new(vec![1.0; 9], vec![1, 1, 3, 3]);
        let y = conv(w, None, 1, 1, 1).forward(&x);
        assert_eq!(y.shape, vec![1, 1, 2, 2]);
        assert_eq!(y.data, vec![10.0, 10.0, 10.0, 10.0]);
    }

    #[test]
    fn stride_2() {
        // input 4x4 = 1..16, 2x2 ones kernel, stride 2 -> [[14,22],[46,54]]
        let x = Tensor::new((1..=16).map(|v| v as f32).collect(), vec![1, 1, 4, 4]);
        let w = Tensor::new(vec![1.0; 4], vec![1, 1, 2, 2]);
        let y = conv(w, None, 2, 0, 1).forward(&x);
        assert_eq!(y.data, vec![14.0, 22.0, 46.0, 54.0]);
    }

    #[test]
    fn depthwise_groups() {
        // 2 channels, groups=2, 1x1 kernels [2] and [3]: each channel scaled independently
        let x = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![1, 2, 2, 2]);
        let w = Tensor::new(vec![2.0, 3.0], vec![2, 1, 1, 1]);
        let y = conv(w, None, 1, 0, 2).forward(&x);
        assert_eq!(y.data, vec![2.0, 4.0, 6.0, 8.0, 15.0, 18.0, 21.0, 24.0]);
    }

    #[test]
    fn bias_is_added() {
        let x = Tensor::new(vec![1.0], vec![1, 1, 1, 1]);
        let w = Tensor::new(vec![2.0], vec![1, 1, 1, 1]);
        let b = Tensor::new(vec![0.5], vec![1]);
        let y = conv(w, Some(b), 1, 0, 1).forward(&x);
        assert_eq!(y.data, vec![2.5]);
    }

    #[test]
    #[should_panic(expected = "Conv2d")]
    fn panics_on_channel_mismatch() {
        let x = Tensor::zeros(&[1, 3, 4, 4]);
        let w = Tensor::new(vec![0.0; 4], vec![1, 4, 1, 1]); // expects 4 input channels
        conv(w, None, 1, 0, 1).forward(&x);
    }

    #[test]
    #[should_panic(expected = "Conv2d")]
    fn panics_on_bias_length_mismatch() {
        let x = Tensor::zeros(&[1, 1, 1, 1]);
        let w = Tensor::new(vec![1.0], vec![1, 1, 1, 1]); // 1 output channel
        let b = Tensor::new(vec![0.5, 0.5], vec![2]); // 2 bias entries
        conv(w, Some(b), 1, 0, 1).forward(&x);
    }

    #[test]
    #[should_panic(expected = "Conv2d")]
    fn panics_on_out_channels_not_divisible_by_groups() {
        let x = Tensor::zeros(&[1, 2, 1, 1]);
        let w = Tensor::new(vec![0.0; 3], vec![3, 1, 1, 1]); // out_c=3, groups=2
        conv(w, None, 1, 0, 2).forward(&x);
    }
}
