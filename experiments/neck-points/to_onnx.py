"""Turn the trained model (neck-deep.pt from cell_2b_train.py) into the file the app reads: to_onnx.py [OUT.onnx]

Run in the project folder with PyTorch installed.
"""
import importlib, pkgutil, sys
import torch, torch.nn.functional as F
import torch.onnx._internal as inside
sys.path.insert(0, "experiments/neck-points")
from neck_model_2 import Net
net = Net(); w = net.w


class Maps(torch.nn.Module):
    """Pictures (2, 3, 448, 448) to heat maps (2, 6, 64, 64): choker, resting spot and length unknown, each left and right."""
    def forward(self, x):
        layer = lambda q, a, b: F.gelu(F.group_norm(F.conv2d(q, w[a + ".weight"], w[a + ".bias"], padding=1), 8, w[b + ".weight"], w[b + ".bias"]))
        q = net.body(x).transpose(1, 2).reshape(-1, 384, 32, 32)
        q = layer(F.interpolate(layer(layer(q, "start.0", "start.1"), "mix.0", "mix.1"), scale_factor=2, mode="bilinear", align_corners=False), "grow.1", "grow.2")
        return F.conv2d(q, w["spot.weight"], w["spot.bias"])


for m in pkgutil.walk_packages(inside.__path__, inside.__name__ + "."):      # this step needs the onnx package but adds nothing here, so it is skipped
    if m.name.endswith("onnx_proto_utils"):
        part = importlib.import_module(m.name)
        if hasattr(part, "_add_onnxscript_fn"):
            part._add_onnxscript_fn = lambda model, functions: model
out = sys.argv[1] if len(sys.argv) > 1 else "tryon/models/neck_points.onnx"
torch.onnx.export(Maps(), torch.zeros(2, 3, 448, 448), out, dynamo=False, opset_version=17)
print("saved", out)
