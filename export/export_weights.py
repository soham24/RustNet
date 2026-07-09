#!/usr/bin/env python3
"""One-time export of pretrained MobileNetV2 weights + test fixtures to .rustnet format.

Format: u64 LE header length, JSON header {name: {shape, offset, nbytes}}, raw LE f32 data.
"""
import json
import struct
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = ROOT / "weights"
FIXTURES_DIR = ROOT / "fixtures"
LABELS_PATH = ROOT / "rustnet" / "src" / "imagenet_labels.txt"
DOG_URL = "https://github.com/pytorch/hub/raw/master/images/dog.jpg"


def save_rustnet(path: Path, tensors: dict) -> None:
    header = {}
    blobs = []
    offset = 0
    for name, t in tensors.items():
        arr = np.ascontiguousarray(t.detach().numpy().astype("<f4"))
        b = arr.tobytes()
        header[name] = {"shape": list(arr.shape), "offset": offset, "nbytes": len(b)}
        offset += len(b)
        blobs.append(b)
    hj = json.dumps(header).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        for b in blobs:
            f.write(b)
    total = 8 + len(hj) + sum(len(b) for b in blobs)
    print(f"wrote {path} ({total} bytes, {len(tensors)} tensors)")


def export_weights(model) -> None:
    tensors = {
        k: v for k, v in model.state_dict().items() if "num_batches_tracked" not in k
    }
    save_rustnet(WEIGHTS_DIR / "mobilenetv2.rustnet", tensors)


def export_labels(weights) -> None:
    LABELS_PATH.write_text("\n".join(weights.meta["categories"]) + "\n", encoding="utf-8")
    print(f"wrote {LABELS_PATH}")


def export_golden() -> None:
    torch.manual_seed(0)
    t = {}
    with torch.no_grad():
        conv = torch.nn.Conv2d(3, 4, 3, stride=2, padding=1)
        x = torch.randn(1, 3, 8, 8)
        t["conv.input"], t["conv.weight"], t["conv.bias"] = x, conv.weight, conv.bias
        t["conv.output"] = conv(x)

        dw = torch.nn.Conv2d(4, 4, 3, padding=1, groups=4, bias=False)
        x = torch.randn(1, 4, 6, 6)
        t["dw.input"], t["dw.weight"] = x, dw.weight
        t["dw.output"] = dw(x)

        bn = torch.nn.BatchNorm2d(3).eval()
        bn.weight.copy_(torch.randn(3))
        bn.bias.copy_(torch.randn(3))
        bn.running_mean.copy_(torch.randn(3))
        bn.running_var.copy_(torch.rand(3) + 0.5)
        x = torch.randn(1, 3, 4, 4)
        t["bn.input"], t["bn.weight"], t["bn.bias"] = x, bn.weight, bn.bias
        t["bn.mean"], t["bn.var"] = bn.running_mean, bn.running_var
        t["bn.output"] = bn(x)

        lin = torch.nn.Linear(10, 5)
        x = torch.randn(2, 10)
        t["linear.input"], t["linear.weight"], t["linear.bias"] = x, lin.weight, lin.bias
        t["linear.output"] = lin(x)
    save_rustnet(FIXTURES_DIR / "golden.rustnet", t)


def export_dog_reference(model, weights) -> None:
    dog_path = FIXTURES_DIR / "dog.jpg"
    if not dog_path.exists():
        urllib.request.urlretrieve(DOG_URL, dog_path)
        print(f"downloaded {dog_path}")
    from PIL import Image

    img = Image.open(dog_path).convert("RGB")
    tf = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    x = tf(img).unsqueeze(0)
    t = {"input": x}
    with torch.no_grad():
        y = x
        for i, m in enumerate(model.features):
            y = m(y)
            if i in (0, 3, 7, 18):
                t[f"features.{i}"] = y
        y = y.mean(dim=(2, 3))
        logits = model.classifier(y)
    t["logits"] = logits
    save_rustnet(FIXTURES_DIR / "dog_reference.rustnet", t)

    cats = weights.meta["categories"]
    top5 = logits[0].topk(5)
    print("PyTorch top-5:", [(cats[i], round(float(v), 3)) for v, i in zip(top5.values, top5.indices)])
    (FIXTURES_DIR / "expected_top1.txt").write_text(cats[int(top5.indices[0])] + "\n", encoding="utf-8")


def main() -> None:
    WEIGHTS_DIR.mkdir(exist_ok=True)
    FIXTURES_DIR.mkdir(exist_ok=True)
    weights = MobileNet_V2_Weights.IMAGENET1K_V1
    model = mobilenet_v2(weights=weights).eval()
    export_weights(model)
    export_labels(weights)
    export_golden()
    export_dog_reference(model, weights)


if __name__ == "__main__":
    main()
