use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::tensor::Tensor;

#[derive(Deserialize)]
struct TensorMeta {
    shape: Vec<usize>,
    offset: usize,
    nbytes: usize,
}

/// Named tensor collection loaded from a .rustnet file.
pub struct Weights {
    tensors: HashMap<String, Tensor>,
}

impl Weights {
    pub fn load(path: &Path) -> Weights {
        let bytes = fs::read(path)
            .unwrap_or_else(|e| panic!("cannot read weights file {}: {e}", path.display()));
        Weights::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Weights {
        assert!(bytes.len() >= 8, "rustnet file too short");
        let header_len = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
        assert!(
            8 + header_len <= bytes.len(),
            "rustnet header length {header_len} exceeds file size {}",
            bytes.len()
        );
        let header: HashMap<String, TensorMeta> =
            serde_json::from_slice(&bytes[8..8 + header_len]).expect("invalid rustnet JSON header");
        let data = &bytes[8 + header_len..];
        let mut tensors = HashMap::new();
        for (name, meta) in header {
            assert!(
                meta.offset + meta.nbytes <= data.len(),
                "tensor '{name}': data range {}..{} exceeds data section length {}",
                meta.offset,
                meta.offset + meta.nbytes,
                data.len()
            );
            let raw = &data[meta.offset..meta.offset + meta.nbytes];
            let values: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            assert_eq!(
                values.len(),
                meta.shape.iter().product::<usize>(),
                "tensor '{name}': nbytes does not match shape {:?}",
                meta.shape
            );
            tensors.insert(name, Tensor::new(values, meta.shape));
        }
        Weights { tensors }
    }

    /// Fetch a tensor by name, asserting its shape. Clones (one-time model construction cost).
    pub fn get(&self, name: &str, shape: &[usize]) -> Tensor {
        let t = self.tensor(name);
        assert_eq!(
            t.shape, shape,
            "tensor '{name}': expected shape {shape:?}, file has {:?}",
            t.shape
        );
        t.clone()
    }

    pub fn tensor(&self, name: &str) -> &Tensor {
        self.tensors
            .get(name)
            .unwrap_or_else(|| panic!("missing tensor '{name}'"))
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds a valid 2-tensor .rustnet byte blob in memory:
    /// "a" shape [2,2] = [1,2,3,4], "b" shape [3] = [5,6,7].
    fn tiny_file() -> Vec<u8> {
        let header = br#"{"a":{"shape":[2,2],"offset":0,"nbytes":16},"b":{"shape":[3],"offset":16,"nbytes":12}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn parses_tensors() {
        let w = Weights::from_bytes(&tiny_file());
        assert_eq!(w.len(), 2);
        let a = w.get("a", &[2, 2]);
        assert_eq!(a.data, vec![1.0, 2.0, 3.0, 4.0]);
        let b = w.tensor("b");
        assert_eq!(b.data, vec![5.0, 6.0, 7.0]);
    }

    #[test]
    #[should_panic(expected = "missing tensor 'nope'")]
    fn panics_on_missing_tensor() {
        Weights::from_bytes(&tiny_file()).get("nope", &[1]);
    }

    #[test]
    #[should_panic(expected = "expected shape")]
    fn panics_on_shape_mismatch() {
        Weights::from_bytes(&tiny_file()).get("a", &[4]);
    }

    #[test]
    #[should_panic(expected = "exceeds file size")]
    fn panics_on_truncated_header() {
        // Keep the 8-byte length prefix plus a few header bytes, so
        // header_len points past the end of the file.
        let mut bytes = tiny_file();
        bytes.truncate(12);
        Weights::from_bytes(&bytes);
    }

    #[test]
    #[should_panic(expected = "tensor 'b'")]
    fn panics_on_tensor_data_out_of_bounds() {
        // Same layout as tiny_file() but "b" claims 999 bytes, running far
        // past the end of the data section.
        let header = br#"{"a":{"shape":[2,2],"offset":0,"nbytes":16},"b":{"shape":[3],"offset":16,"nbytes":999}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        for v in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        Weights::from_bytes(&bytes);
    }
}
