"""
Export pretrained ImageNet-1K MobileNetV3-Small to ONNX (~9.8 MB)
for zero-training semantic non-skin image rejection (posters, buildings, walls, objects).
"""
import json
import torch
from torchvision import models

weights = models.MobileNet_V3_Small_Weights.DEFAULT
categories = weights.meta["categories"]

with open("imagenet_classes.json", "w", encoding="utf-8") as f:
    json.dump(categories, f)

model = models.mobilenet_v3_small(weights=weights)
model.eval()

dummy = torch.randn(1, 3, 224, 224)
export_kwargs = dict(
    export_params=True,
    opset_version=14,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
)
try:
    torch.onnx.export(model, dummy, "imagenet_gate.onnx", dynamo=False, **export_kwargs)
except TypeError:
    torch.onnx.export(model, dummy, "imagenet_gate.onnx", **export_kwargs)

print(f"Exported imagenet_gate.onnx and imagenet_classes.json ({len(categories)} classes)")
