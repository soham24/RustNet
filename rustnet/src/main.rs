use std::env;
use std::path::PathBuf;
use std::process::exit;

use rustnet::imagenet::{labels, preprocess, softmax, top_k};
use rustnet::loader::Weights;
use rustnet::model::mobilenet_v2;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 || args[1] != "classify" {
        eprintln!("usage: rustnet classify <image> [weights.rustnet]");
        exit(2);
    }
    let weights_path = args
        .get(3)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("weights/mobilenetv2.rustnet"));

    let img = image::open(&args[2])
        .unwrap_or_else(|e| panic!("cannot open image {}: {e}", args[2]));
    let x = preprocess(&img);
    let model = mobilenet_v2(&Weights::load(&weights_path));
    let logits = model.forward(&x);
    let probs = softmax(&logits.data);
    let names = labels();
    for (i, p) in top_k(&probs, 5) {
        println!("{:>6.2}%  {}", p * 100.0, names[i]);
    }
}
