"""The second neck-point model (DINOv2-Small, both photo sets, choker and resting spot) in plain PyTorch. Trial only: non-commercial training photos."""
import numpy as np, torch, torch.nn.functional as F, neck_model
class Net(neck_model.Net):
    def __init__(self, path="tryon-data/neck-points/model-2/neck-deep.pt"):
        d = torch.load(path, weights_only=True, map_location="cpu"); self.w = w = {k: v.float() if v.is_floating_point() else v for k, v in d["weights"].items()}; self.why = d["why"]; self.window = d["window"]; self.rest = d["rest"]
        p = w["body.embeddings.position_embeddings"]; self.pos = torch.cat([p[:, :1], F.interpolate(p[:, 1:].reshape(1, 37, 37, 384).permute(0, 3, 1, 2), size=(32, 32), mode="bicubic", align_corners=False).flatten(2).transpose(1, 2)], 1)
        ys, xs = torch.meshgrid((torch.arange(64) + .5) / 64, (torch.arange(64) + .5) / 64, indexing="ij"); self.spots = torch.stack([xs, ys], -1).reshape(-1, 2)
    @torch.no_grad()
    def __call__(self, x, drops=(2., 6.)):
        """x: 448 x 448 pictures. For each drop in cm (None = not known): points as a share of the picture, how sure, what hides them."""
        w = self.w; layer = lambda f, a, b: F.gelu(F.group_norm(F.conv2d(f, w[a + ".weight"], w[a + ".bias"], padding=1), 8, w[b + ".weight"], w[b + ".bias"])); f = self.body(x).transpose(1, 2).reshape(len(x), 384, 32, 32)
        f = layer(F.interpolate(layer(layer(f, "start.0", "start.1"), "mix.0", "mix.1"), scale_factor=2, mode="bilinear", align_corners=False), "grow.1", "grow.2"); choker, rest, guess = F.conv2d(f, w["spot.weight"], w["spot.bias"]).flatten(2).chunk(3, 1); out = []
        for d in drops:
            a = None if d is None else min(max((d - 2) / (self.rest - 2), 0), 1); p = (guess if d is None else (1 - a) * choker + a * rest).softmax(-1); why = F.linear(torch.einsum("bsn,bcn->bsc", p, f.flatten(2)), w["why.weight"], w["why.bias"]).argmax(-1)
            top = self.spots[p.argmax(-1)]; q = p * (((self.spots[None, None] - top[:, :, None]) * 64).pow(2).sum(-1) < 3.5 ** 2); sure = q.sum(-1); out.append((((q[..., None] * self.spots).sum(-2) / sure[..., None]).numpy(), sure.numpy(), why.numpy()))
        return out
