use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView};

use crate::tensor::Tensor;

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// torchvision-style ImageNet preprocessing:
/// resize shorter side to 256 (bilinear), center-crop 224, scale to [0,1], normalize.
pub fn preprocess(img: &DynamicImage) -> Tensor {
    let (w, h) = img.dimensions();
    let (nw, nh) = if w <= h {
        (256u32, (256.0 * h as f64 / w as f64).round() as u32)
    } else {
        ((256.0 * w as f64 / h as f64).round() as u32, 256u32)
    };
    let resized = img.resize_exact(nw, nh, FilterType::Triangle);
    let cropped = resized
        .crop_imm((nw - 224) / 2, (nh - 224) / 2, 224, 224)
        .to_rgb8();
    let mut t = Tensor::zeros(&[1, 3, 224, 224]);
    for y in 0..224usize {
        for x in 0..224usize {
            let px = cropped.get_pixel(x as u32, y as u32);
            for c in 0..3 {
                let v = px[c] as f32 / 255.0;
                t.set(&[0, c, y, x], (v - MEAN[c]) / STD[c]);
            }
        }
    }
    t
}

/// The 1000 ImageNet class names, index = class id.
pub fn labels() -> Vec<&'static str> {
    include_str!("imagenet_labels.txt").lines().collect()
}

/// Numerically stable softmax.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    let m = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|v| (v - m).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|e| e / sum).collect()
}

/// Indices and values of the k largest entries, descending.
pub fn top_k(probs: &[f32], k: usize) -> Vec<(usize, f32)> {
    let mut idx: Vec<usize> = (0..probs.len()).collect();
    idx.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
    idx.into_iter().take(k).map(|i| (i, probs[i])).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn labels_has_1000_classes() {
        let l = labels();
        assert_eq!(l.len(), 1000);
        assert_eq!(l[258], "Samoyed"); // well-known ImageNet index
    }

    #[test]
    fn softmax_sums_to_one_and_orders() {
        let p = softmax(&[1.0, 2.0, 3.0]);
        assert!((p.iter().sum::<f32>() - 1.0).abs() < 1e-6);
        assert!(p[2] > p[1] && p[1] > p[0]);
    }

    #[test]
    fn softmax_is_stable_for_large_logits() {
        let p = softmax(&[1000.0, 1000.0]);
        assert!((p[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn top_k_returns_descending() {
        let t = top_k(&[0.1, 0.5, 0.4], 2);
        assert_eq!(t[0].0, 1);
        assert_eq!(t[1].0, 2);
    }

    #[test]
    fn preprocess_gray_image_normalizes() {
        // uniform gray 128 -> per channel (128/255 - mean) / std
        let img = image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(
            300,
            300,
            image::Rgb([128, 128, 128]),
        ));
        let t = preprocess(&img);
        assert_eq!(t.shape, vec![1, 3, 224, 224]);
        let expected_r = (128.0 / 255.0 - 0.485) / 0.229;
        assert!((t.get(&[0, 0, 112, 112]) - expected_r).abs() < 1e-4);
    }
}
