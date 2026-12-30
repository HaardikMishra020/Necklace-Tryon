"""The trained neck-point model (DINOv2-Small and a small head) in plain PyTorch. Trial only: its training photos are for non-commercial research."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
H, W, MAP = 448, 336, (64, 48)

class Net:
    def __init__(self, path="tryon-data/neck-points/model/neck-dino.pt"):
        d = torch.load(path, weights_only=True, map_location="cpu"); self.w = {k: v.float() if v.is_floating_point() else v for k, v in d["weights"].items()}; self.why = d["why"]; w = self.w
        p = w["body.embeddings.position_embeddings"]; grid = F.interpolate(p[:, 1:].reshape(1, 37, 37, 384).permute(0, 3, 1, 2), size=(H // 14, W // 14), mode="bicubic", align_corners=False).flatten(2).transpose(1, 2)
        self.pos = torch.cat([p[:, :1], grid], 1); ys, xs = torch.meshgrid((torch.arange(MAP[0]) + .5) / MAP[0], (torch.arange(MAP[1]) + .5) / MAP[1], indexing="ij"); self.spots = torch.stack([xs, ys], -1).reshape(-1, 2)
    def body(self, x):
        w = self.w; x = F.conv2d(x, w["body.embeddings.patch_embeddings.projection.weight"], w["body.embeddings.patch_embeddings.projection.bias"], stride=14).flatten(2).transpose(1, 2)
        x = torch.cat([w["body.embeddings.cls_token"].expand(len(x), -1, -1), x], 1) + self.pos
        for i in range(12):
            g = lambda n: w[f"body.encoder.layer.{i}.{n}"]; lin = lambda y, n: F.linear(y, g(n + ".weight"), g(n + ".bias")); norm = lambda y, n: F.layer_norm(y, (384,), g(n + ".weight"), g(n + ".bias"), 1e-6)
            y = norm(x, "norm1"); q, k, v = (lin(y, f"attention.{n}_proj").reshape(len(x), -1, 6, 64).transpose(1, 2) for n in "qkv")
            x = x + g("layer_scale1.lambda1") * lin(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(x.shape), "attention.o_proj")
            x = x + g("layer_scale2.lambda1") * lin(F.gelu(lin(norm(x, "norm2"), "mlp.fc1")), "mlp.fc2")
        return F.layer_norm(x, (384,), w["body.layernorm.weight"], w["body.layernorm.bias"], 1e-6)[:, 1:]
    @torch.no_grad()
    def __call__(self, x):
        """x: pictures 448 x 336, normalised. Returns points (share of width, height), how sure, and what hides them."""
        w = self.w; f = self.body(x).transpose(1, 2).reshape(len(x), 384, 32, 24)
        f = F.gelu(F.group_norm(F.conv2d(f, w["start.0.weight"], w["start.0.bias"], padding=1), 8, w["start.1.weight"], w["start.1.bias"]))
        f = F.interpolate(f, scale_factor=2, mode="bilinear", align_corners=False); f = F.gelu(F.group_norm(F.conv2d(f, w["grow.0.1.weight"], w["grow.0.1.bias"], padding=1), 8, w["grow.0.2.weight"], w["grow.0.2.bias"]))
        p = F.conv2d(f, w["spot.weight"], w["spot.bias"]).flatten(2).softmax(-1); why = F.linear(torch.einsum("bsn,bcn->bsc", p, f.flatten(2)), w["why.weight"], w["why.bias"]).argmax(-1)
        top = self.spots[p.argmax(-1)]; near = ((self.spots[None, None] - top[:, :, None]) * torch.tensor([MAP[1], MAP[0]])).pow(2).sum(-1) < 3.5 ** 2; q = p * near; sure = q.sum(-1)
        return ((q[..., None] * self.spots).sum(-2) / sure[..., None]).numpy(), sure.numpy(), why.numpy()

def ready(img):
    """A BGR picture of 448 x 336 as the model wants it."""
    return torch.from_numpy(((img[..., ::-1].astype(np.float32) / 255 - (.485, .456, .406)) / (.229, .224, .225)).transpose(2, 0, 1).astype(np.float32))
