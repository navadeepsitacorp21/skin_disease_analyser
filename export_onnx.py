"""
Export PyTorch EfficientNet-B0 (10-class) to lightweight ONNX format
for low-memory cloud deployment (e.g. Render 512MB Free Tier) and .NET OnnxRuntime.
"""
import torch
from model_engine import load_model


def export_to_onnx(pth_path="best_model_10class.pth", onnx_path="best_model_10class.onnx"):
    print(f"Loading {pth_path}...")
    model = load_model(pth_path, device="cpu")
    model.eval()

    # Dummy input matching RGB (1, 3, 224, 224)
    dummy_input = torch.randn(1, 3, 224, 224, requires_grad=False)

    print(f"Exporting to {onnx_path}...")
    export_kwargs = dict(
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"}
        }
    )
    try:
        torch.onnx.export(model, dummy_input, onnx_path, dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, dummy_input, onnx_path, **export_kwargs)

    print(f"ONNX export completed successfully: {onnx_path}")


if __name__ == "__main__":
    export_to_onnx()
