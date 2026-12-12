"""Eğitilmiş modelleri (best_model.pth) web uygulamasının kullandığı ONNX dosyalarına çevirir.

    training/<Model>/outputs/checkpoints/best_model.pth  ->  web/freshcheck_model_paketi/models/<id>.onnx

Her model için PyTorch ve onnxruntime çıktıları karşılaştırılır; fark eşiği aşarsa betik hata verir.
web/freshcheck_model_paketi/config.json DEĞİŞTİRİLMEZ (eşik, test doğruluğu vb. orada elle tutulur);
yalnızca sınıf listesinin checkpoint ile aynı olduğu kontrol edilir.

Kullanım (repo kökünden):
    python tools/export_onnx.py
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, resnet18

REPO = Path(__file__).resolve().parents[1]
PAKET = REPO / "web" / "freshcheck_model_paketi"
MODELLER = {  # klasör adı -> web uygulamasındaki model kimliği
    "EfficientNet-B0": "efficientnetb0",
    "ResNet-18": "resnet18",
}
MAKS_FARK = 1e-3


def build(name: str, n: int) -> nn.Module:
    if name == "EfficientNet-B0":
        m = efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, n)
    else:
        m = resnet18(weights=None)
        m.fc = nn.Linear(m.fc.in_features, n)
    return m


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    cfg = json.loads((PAKET / "config.json").read_text(encoding="utf-8"))
    (PAKET / "models").mkdir(parents=True, exist_ok=True)

    for name, kimlik in MODELLER.items():
        ckpt_path = REPO / "training" / name / "outputs" / "checkpoints" / "best_model.pth"
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if ckpt["class_names"] != cfg["class_names"]:
            raise SystemExit(f"{name}: checkpoint sınıfları config.json ile uyuşmuyor")

        m = build(name, len(ckpt["class_names"]))
        m.load_state_dict(ckpt["model_state"])
        m.eval()

        onnx_path = PAKET / "models" / f"{kimlik}.onnx"
        torch.onnx.export(
            m, torch.randn(1, 3, 224, 224), str(onnx_path),
            input_names=["input"], output_names=["logits"],
            dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
            opset_version=17, dynamo=False,
        )

        x = torch.randn(4, 3, 224, 224)
        with torch.no_grad():
            ref = m(x).numpy()
        got = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"]).run(
            None, {"input": x.numpy()})[0]
        fark = float(np.abs(ref - got).max())
        if fark > MAKS_FARK:
            raise SystemExit(f"{name}: PyTorch ve ONNX çıktıları farklı (max |fark| = {fark:.2e})")

        print(f"{name:16s} epoch {ckpt['epoch']:>2}  val Macro-F1 {ckpt['val_macro_f1']:.4f}  "
              f"max|fark| {fark:.1e}  {onnx_path.stat().st_size / 1e6:.1f} MB  sha256 {sha256(onnx_path)[:16]}…")


if __name__ == "__main__":
    main()
