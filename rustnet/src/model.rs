use crate::layers::{BatchNorm2d, Conv2d, GlobalAvgPool, Layer, Linear, ReLU6, Sequential};
use crate::loader::Weights;
use crate::tensor::Tensor;

/// MobileNetV2 building block: (optional 1x1 expand) -> 3x3 depthwise -> 1x1 project,
/// with a residual connection when stride == 1 and channel count is unchanged.
pub struct InvertedResidual {
    pub conv: Sequential,
    pub use_res: bool,
}

impl Layer for InvertedResidual {
    fn forward(&self, x: &Tensor) -> Tensor {
        let mut y = self.conv.forward(x);
        if self.use_res {
            assert_eq!(
                y.shape, x.shape,
                "InvertedResidual: residual add shape mismatch (block output {:?} vs input {:?})",
                y.shape, x.shape
            );
            for (o, i) in y.data.iter_mut().zip(x.data.iter()) {
                *o += *i;
            }
        }
        y
    }
}

pub struct MobileNetV2 {
    pub features: Sequential,
    pub pool: GlobalAvgPool,
    pub classifier: Linear,
}

impl MobileNetV2 {
    pub fn forward(&self, x: &Tensor) -> Tensor {
        self.classifier
            .forward(&self.pool.forward(&self.features.forward(x)))
    }
}

fn batch_norm(w: &Weights, prefix: &str, c: usize) -> BatchNorm2d {
    BatchNorm2d {
        weight: w.get(&format!("{prefix}.weight"), &[c]),
        bias: w.get(&format!("{prefix}.bias"), &[c]),
        running_mean: w.get(&format!("{prefix}.running_mean"), &[c]),
        running_var: w.get(&format!("{prefix}.running_var"), &[c]),
        eps: 1e-5,
    }
}

/// torchvision ConvBNReLU: {prefix}.0 = conv (no bias), {prefix}.1 = BN, then ReLU6.
fn conv_bn_relu(
    w: &Weights,
    prefix: &str,
    in_c: usize,
    out_c: usize,
    k: usize,
    stride: usize,
    groups: usize,
) -> Sequential {
    Sequential {
        layers: vec![
            Box::new(Conv2d {
                weight: w.get(&format!("{prefix}.0.weight"), &[out_c, in_c / groups, k, k]),
                bias: None,
                stride,
                padding: (k - 1) / 2,
                groups,
            }),
            Box::new(batch_norm(w, &format!("{prefix}.1"), out_c)),
            Box::new(ReLU6),
        ],
    }
}

fn inverted_residual(
    w: &Weights,
    prefix: &str,
    in_c: usize,
    out_c: usize,
    stride: usize,
    expand: usize,
) -> InvertedResidual {
    let hidden = in_c * expand;
    let mut layers: Vec<Box<dyn Layer>> = Vec::new();
    let mut i = 0;
    if expand != 1 {
        layers.push(Box::new(conv_bn_relu(
            w,
            &format!("{prefix}.conv.0"),
            in_c,
            hidden,
            1,
            1,
            1,
        )));
        i = 1;
    }
    layers.push(Box::new(conv_bn_relu(
        w,
        &format!("{prefix}.conv.{i}"),
        hidden,
        hidden,
        3,
        stride,
        hidden, // depthwise: groups == channels
    )));
    layers.push(Box::new(Conv2d {
        weight: w.get(&format!("{prefix}.conv.{}.weight", i + 1), &[out_c, hidden, 1, 1]),
        bias: None,
        stride: 1,
        padding: 0,
        groups: 1,
    }));
    layers.push(Box::new(batch_norm(w, &format!("{prefix}.conv.{}", i + 2), out_c)));
    InvertedResidual {
        conv: Sequential { layers },
        use_res: stride == 1 && in_c == out_c,
    }
}

/// Builds torchvision MobileNetV2 from a loaded weights map.
pub fn mobilenet_v2(w: &Weights) -> MobileNetV2 {
    // (expand_ratio t, out_channels c, repeats n, first_stride s)
    const CFG: [(usize, usize, usize, usize); 7] = [
        (1, 16, 1, 1),
        (6, 24, 2, 2),
        (6, 32, 3, 2),
        (6, 64, 4, 2),
        (6, 96, 3, 1),
        (6, 160, 3, 2),
        (6, 320, 1, 1),
    ];
    let mut features: Vec<Box<dyn Layer>> = Vec::new();
    features.push(Box::new(conv_bn_relu(w, "features.0", 3, 32, 3, 2, 1)));
    let mut in_c = 32;
    let mut idx = 1;
    for (t, c, n, s) in CFG {
        for i in 0..n {
            let stride = if i == 0 { s } else { 1 };
            features.push(Box::new(inverted_residual(
                w,
                &format!("features.{idx}"),
                in_c,
                c,
                stride,
                t,
            )));
            in_c = c;
            idx += 1;
        }
    }
    features.push(Box::new(conv_bn_relu(w, "features.18", in_c, 1280, 1, 1, 1)));
    MobileNetV2 {
        features: Sequential { layers: features },
        pool: GlobalAvgPool,
        classifier: Linear {
            weight: w.get("classifier.1.weight", &[1000, 1280]),
            bias: w.get("classifier.1.bias", &[1000]),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layers::{Layer, ReLU6, Sequential};
    use crate::tensor::Tensor;

    #[test]
    fn inverted_residual_adds_input_when_use_res() {
        let block = InvertedResidual {
            conv: Sequential { layers: vec![Box::new(ReLU6)] },
            use_res: true,
        };
        let x = Tensor::new(vec![-1.0, 2.0], vec![1, 1, 1, 2]);
        // relu6(x) + x = [0,-1... ] -> [0 + -1, 2 + 2] = [-1, 4]
        assert_eq!(block.forward(&x).data, vec![-1.0, 4.0]);
    }

    #[test]
    fn inverted_residual_skips_add_without_use_res() {
        let block = InvertedResidual {
            conv: Sequential { layers: vec![Box::new(ReLU6)] },
            use_res: false,
        };
        let x = Tensor::new(vec![-1.0, 2.0], vec![1, 1, 1, 2]);
        assert_eq!(block.forward(&x).data, vec![0.0, 2.0]);
    }

    #[test]
    #[should_panic(expected = "InvertedResidual")]
    fn inverted_residual_panics_on_residual_shape_mismatch() {
        // GlobalAvgPool changes the shape [1,1,1,2] -> [1,1], so the residual add must panic.
        let block = InvertedResidual {
            conv: Sequential { layers: vec![Box::new(crate::layers::GlobalAvgPool)] },
            use_res: true,
        };
        block.forward(&Tensor::new(vec![1.0, 2.0], vec![1, 1, 1, 2]));
    }
}
