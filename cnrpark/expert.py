"""Team 6 - the expert of method F: a big network that already knows what things in pictures look like.

DINOv2-S (Meta, 2023) taught itself with 142 million pictures, without labels. It has 22 million weights, SlotNet has
0.3 million. We did not change this network. It turns the picture of one slot into 1536 numbers ("features").
What we trained is only the last step (train_expert.py): one linear layer that turns the 1536 numbers into a score,
above 0 means "car". The expert is slow, so method F asks it only about slots where SlotNet is not sure.

  dinov2_small.pt    the network, official weights in half precision (python train_expert.py get)
  expert_line.pt     our last step: 1536 weights and one number to add
"""
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
NETWORK, LINE = os.path.join(HERE, "dinov2_small.pt"), os.path.join(HERE, "expert_line.pt")
RECIPE = "dinov2-s, 168 px, 1.5 slots, summary + all + slot mean + slot max, night: blur 1.0, std + 0.008"
SIZE, SPAN, PIECE = 168, 1.5, 14                               # a patch: 168 x 168 pixels, 1.5 slot widths, pieces of 14
STRAIGHT = np.array([[1.0, 0, 0], [0, 1.0, 0]])                # cut a patch as it is, not moved
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)    # the brightness DINOv2 is used to
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Block(nn.Module):
    """One transformer layer: every piece of the patch looks at all other pieces, then is worked on alone."""
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(d, eps=1e-6), nn.LayerNorm(d, eps=1e-6)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc1, self.fc2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.scale1, self.scale2 = nn.Parameter(torch.ones(d)), nn.Parameter(torch.ones(d))

    def forward(self, x):
        n, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        seen = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, t, d)
        x = x + self.scale1 * self.proj(seen)
        return x + self.scale2 * self.fc2(F.gelu(self.fc1(self.norm2(x))))


class Dino(nn.Module):
    """DINOv2 ViT-S/14 with registers. A patch becomes 12 x 12 pieces of 14 x 14 pixels."""
    def __init__(self, d=384, depth=12, heads=6, side=SIZE // PIECE):
        super().__init__()
        self.pieces = nn.Conv2d(3, d, PIECE, PIECE)
        self.start = nn.Parameter(torch.zeros(1, 5, d))                                  # 1 summary + 4 helpers
        self.place = nn.Parameter(torch.zeros(1, side * side, d))                        # where each piece is
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(d, eps=1e-6)

    def forward(self, x):
        x = self.pieces(x)
        n, d, h, w = x.shape
        x = torch.cat([self.start.expand(n, -1, -1), x.flatten(2).transpose(1, 2) + self.place], 1)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x[:, 0], x[:, 5:].transpose(1, 2).reshape(n, d, h, w)                     # summary, map of the pieces


def smooth(x, sigma=1.0):
    line = torch.exp(-torch.arange(-3, 4, device=x.device, dtype=x.dtype) ** 2 / (2 * sigma ** 2))
    line = (line / line.sum()).view(1, 1, 1, 7).expand(3, 1, 1, 7)
    x = F.conv2d(F.pad(x, (3, 3, 3, 3), mode="replicate"), line, groups=3)
    return F.conv2d(x, line.transpose(2, 3), groups=3)


def same_light(x):
    """Every patch gets the same brightness and contrast. Dark ones are smoothed first and stretched more."""
    mean = x.mean((1, 2, 3), keepdim=True)
    dark = ((0.20 - mean) / 0.10).clamp(0, 1)                                            # 0 = normal, 1 = night
    x = x + dark * (smooth(x) - x)
    std = x.std((1, 2, 3), keepdim=True) + 0.03 - 0.022 * dark
    return ((x - mean) / std * 0.2 + 0.45).clamp(0, 1)


def features(net, x):
    """x: patches, blue-green-red, 0 to 1. Summary, mean of the whole patch, mean and maximum of the slot itself."""
    x = (same_light(x).flip(1) - MEAN.to(x.device)) / STD.to(x.device)
    summary, m = net(x)
    side = m.shape[-1]
    half = round(side / SPAN / 2)
    slot = m[:, :, side // 2 - half:side // 2 + half, side // 2 - half:side // 2 + half]
    return torch.cat([summary, m.mean((2, 3)), slot.mean((2, 3)), slot.amax((2, 3))], 1)


def cut(image, box, a=STRAIGHT):
    """One slot as a patch. a: a 2 x 3 matrix that moves, turns or mirrors the view, for training only."""
    x, y, w, h = box
    half_w, half_h, step, first = SPAN * w / 2, SPAN * h / 2, 2 / SIZE, 1 / SIZE - 1
    m = np.array([[half_w * a[0, 0] * step, half_w * a[0, 1] * step, x + w / 2 + half_w * ((a[0, 0] + a[0, 1]) * first + a[0, 2]) - 0.5],
                  [half_h * a[1, 0] * step, half_h * a[1, 1] * step, y + h / 2 + half_h * ((a[1, 0] + a[1, 1]) * first + a[1, 2]) - 0.5]])
    shrink = np.sqrt(abs(np.linalg.det(m[:, :2])))                                       # picture pixels per patch pixel
    if shrink > 1.33:                                                                    # big slot: blur a little first
        corners = m @ np.array([[0, SIZE, 0, SIZE], [0, 0, SIZE, SIZE], [1, 1, 1, 1]])
        high, wide = image.shape[:2]
        x0, x1 = int(np.clip(corners[0].min() - 4, 0, wide - 2)), int(np.clip(corners[0].max() + 5, 2, wide))
        y0, y1 = int(np.clip(corners[1].min() - 4, 0, high - 2)), int(np.clip(corners[1].max() + 5, 2, high))
        image = cv2.GaussianBlur(image[y0:y1, x0:x1], (0, 0), 0.4 * shrink)
        m[:, 2] -= (x0, y0)
    return cv2.warpAffine(image, m, (SIZE, SIZE), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT_101)


def load_network():
    if not os.path.exists(NETWORK):
        sys.exit(f"{NETWORK} is missing. Get the official weights (84 MB) once: python train_expert.py get")
    net = Dino()
    net.load_state_dict({k: v.float() for k, v in torch.load(NETWORK, map_location="cpu", weights_only=True).items()})
    return net.eval()


def load_expert():
    if not os.path.exists(LINE):
        sys.exit(f"{LINE} is missing. It comes with the project, or make it again with train_expert.py")
    line = torch.load(LINE, map_location="cpu", weights_only=True)
    if line["recipe"] != RECIPE:                              # a line of another recipe would load but answer wrong
        sys.exit(f"{LINE} was made as '{line['recipe']}' but this code is '{RECIPE}'")
    return load_network(), line


def ask_expert(image, slots, expert):
    """Score of the given slots, above 0 = car."""
    net, line = expert
    patches = np.stack([cut(image, s[1:]) for s in slots])
    with torch.inference_mode():
        f = features(net, torch.from_numpy(patches).permute(0, 3, 1, 2).float() / 255)
        return (f @ line["weight"] + line["bias"]).numpy()
