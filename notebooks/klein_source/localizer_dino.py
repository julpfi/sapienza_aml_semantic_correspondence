"""Plain DINOv2 ViT-B/14 localizer (default since v1.1). Pretrained weights only, no LoRA adapter.

Same foreground-minus-background margin rule as the SD localizer in engine.py, with DINOv2 last-block
patch features at 840 px (60 x 60 grid) instead of SD U-Net features (32 x 32). Identical to the
plain_margin_thr0 arm of localizer_v21/localizer_cell.py. Reads S, MS and T only.
"""
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
FG_FRAC, BG_FRAC, TOPK = 0.35, 0.10, 5


class DinoLocalizer:
    def __init__(self, a):
        self.device, self.size = torch.device(a.device), a.dino_size
        if self.size % 14: raise ValueError('--dino-size must be a multiple of the 14 px patch size')
        if a.dino_repo:
            # Offline: a local copy of github.com/facebookresearch/dinov2 plus dinov2_vitb14_pretrain.pth.
            if not a.dino_weights: raise ValueError('--dino-repo needs --dino-weights')
            m = torch.hub.load(str(a.dino_repo), 'dinov2_vitb14', source='local', pretrained=False)
            m.load_state_dict(torch.load(a.dino_weights, map_location='cpu', weights_only=True))
        else:
            # --offline only governs the SD snapshot; this route needs Internet or a warm torch.hub cache.
            try: m = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitb14', trust_repo=True)
            except Exception as e:
                raise RuntimeError('Could not fetch DINOv2 via torch.hub. Turn Internet on, or pass '
                                   '--dino-repo and --dino-weights (or --localizer sd).') from e
        self.model = m.to(self.device).eval().requires_grad_(False)

    @torch.inference_mode()
    def features(self, rgb):
        """uint8 [256, 256, 3] -> unit-norm float32 [C, g, g] with g = dino_size / 14."""
        arr = np.asarray(Image.fromarray(rgb).resize((self.size,) * 2, Image.BICUBIC), dtype=np.float32) / 255.
        x = ((torch.from_numpy(arr).permute(2, 0, 1)[None] - MEAN) / STD).to(self.device)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == 'cuda'):
            f = self.model.get_intermediate_layers(x, n=[len(self.model.blocks) - 1], reshape=True, norm=True)[0]
        return F.normalize(f[0].float(), dim=0)

    @torch.inference_mode()
    def heat(self, s, ms, t):
        """Margin heat map [256, 256]: target patch resembles source part more than source background."""
        fs, ft = self.features(s), self.features(t)
        g = ft.shape[-1]
        frac = F.adaptive_avg_pool2d(torch.as_tensor(ms, device=self.device)[None, None].float(), (g, g)).flatten()
        fg = frac >= FG_FRAC
        if not fg.any(): fg[frac.argmax()] = True
        bg = frac < BG_FRAC
        sim = ft.flatten(1).T @ fs.flatten(1)
        def top(m): return sim[:, m].topk(min(TOPK, int(m.sum())), dim=1).values.mean(1)
        fgscore = top(fg)
        margin = fgscore - (top(bg) if bg.any() else fgscore.median())
        return F.interpolate(margin.reshape(1, 1, g, g), size=(256, 256), mode='bilinear',
                             align_corners=False)[0, 0].cpu().numpy()
