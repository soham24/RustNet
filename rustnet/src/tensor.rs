/// Dense f32 tensor, row-major (last coordinate varies fastest). NCHW by convention.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
}

impl Tensor {
    pub fn new(data: Vec<f32>, shape: Vec<usize>) -> Tensor {
        let numel: usize = shape.iter().product();
        assert_eq!(
            data.len(),
            numel,
            "data length {} does not match shape {:?}",
            data.len(),
            shape
        );
        Tensor { data, shape }
    }

    pub fn zeros(shape: &[usize]) -> Tensor {
        Tensor {
            data: vec![0.0; shape.iter().product()],
            shape: shape.to_vec(),
        }
    }

    fn index(&self, coords: &[usize]) -> usize {
        assert_eq!(
            coords.len(),
            self.shape.len(),
            "expected {} coordinates for shape {:?}, got {}",
            self.shape.len(),
            self.shape,
            coords.len()
        );
        let mut idx = 0;
        for (dim, (&c, &s)) in coords.iter().zip(self.shape.iter()).enumerate() {
            assert!(c < s, "coordinate {c} out of bounds for dim {dim} (size {s})");
            idx = idx * s + c;
        }
        idx
    }

    pub fn get(&self, coords: &[usize]) -> f32 {
        self.data[self.index(coords)]
    }

    pub fn set(&mut self, coords: &[usize], v: f32) {
        let i = self.index(coords);
        self.data[i] = v;
    }

    pub fn max_abs_diff(&self, other: &Tensor) -> f32 {
        assert_eq!(self.shape, other.shape, "shape mismatch in max_abs_diff");
        self.data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max)
    }

    pub fn mean_abs_diff(&self, other: &Tensor) -> f32 {
        assert_eq!(self.shape, other.shape, "shape mismatch in mean_abs_diff");
        let sum: f32 = self
            .data
            .iter()
            .zip(other.data.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        sum / self.data.len() as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_stores_data_and_shape() {
        let t = Tensor::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]);
        assert_eq!(t.shape, vec![2, 3]);
        assert_eq!(t.data.len(), 6);
    }

    #[test]
    #[should_panic]
    fn new_panics_on_length_mismatch() {
        Tensor::new(vec![1.0, 2.0], vec![2, 3]);
    }

    #[test]
    fn zeros_has_right_size() {
        let t = Tensor::zeros(&[1, 3, 2, 2]);
        assert_eq!(t.data.len(), 12);
        assert!(t.data.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn get_is_row_major() {
        // shape [2,3]: data index = row * 3 + col
        let t = Tensor::new(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0], vec![2, 3]);
        assert_eq!(t.get(&[0, 0]), 0.0);
        assert_eq!(t.get(&[0, 2]), 2.0);
        assert_eq!(t.get(&[1, 0]), 3.0);
        assert_eq!(t.get(&[1, 2]), 5.0);
    }

    #[test]
    fn set_then_get_roundtrip() {
        let mut t = Tensor::zeros(&[2, 2, 2, 2]);
        t.set(&[1, 0, 1, 0], 7.5);
        assert_eq!(t.get(&[1, 0, 1, 0]), 7.5);
    }

    #[test]
    #[should_panic]
    fn get_panics_out_of_bounds() {
        let t = Tensor::zeros(&[2, 2]);
        t.get(&[0, 2]);
    }

    #[test]
    fn diff_helpers() {
        let a = Tensor::new(vec![1.0, 2.0], vec![2]);
        let b = Tensor::new(vec![1.5, 1.0], vec![2]);
        assert_eq!(a.max_abs_diff(&b), 1.0);
        assert_eq!(a.mean_abs_diff(&b), 0.75);
    }
}
