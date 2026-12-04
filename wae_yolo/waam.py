"""Wildfire-Aware Attention Module (WAAM) used in WAE-YOLO.

mode='fire'  : Flame WAAM (P3/P4) - intensity/texture/boundary cues + input-conditioned small/large strip-attention gate.
mode='smoke' : Smoke WAAM (P5)    - asymmetric 1x11/11x1 and 1x21/21x1 strip convolutions + input-conditioned gate.

record_stats (default False): if True, eval-mode forward also stores the batch-mean gate values
(last_gate_mean / last_gate_std / last_fusion for fire, last_smoke_gate / last_smoke_gate_std for smoke) for analysis.
These statistics do not affect the output; turning them off removes a few extra kernels at inference.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class WAAM(nn.Module):
    def __init__(self, c1, reduction=16, mode='smoke', record_stats=False):
        super().__init__()
        self.mode = mode
        self.record_stats = record_stats
        mid = max(c1 // reduction, 8)

        self.ca_avg_fc = nn.Sequential(
            nn.Conv2d(c1, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, c1, 1, bias=False),
        )
        self.ca_max_fc = nn.Sequential(
            nn.Conv2d(c1, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, c1, 1, bias=False),
        )
        self.ca_sigmoid = nn.Sigmoid()

        if mode == 'fire':
            self.intensity_branch = nn.Sequential(
                nn.Conv2d(c1, c1 // 4, 1, bias=False),
                nn.BatchNorm2d(c1 // 4),
                nn.SiLU(inplace=True),
                nn.Conv2d(c1 // 4, c1, 1),
                nn.Sigmoid(),
            )

            self.texture_branch = nn.Sequential(
                nn.Conv2d(c1, c1, 3, padding=1, groups=c1, bias=False),
                nn.BatchNorm2d(c1),
                nn.Conv2d(c1, c1, 1),
                nn.Sigmoid(),
            )

            self.boundary_branch = nn.Sequential(
                nn.Conv2d(c1, c1, 3, padding=1, groups=c1, bias=False),
                nn.BatchNorm2d(c1),
            )

            self.fire_base = nn.Sequential(
                nn.Conv2d(c1, c1, 3, padding=1, groups=c1, bias=False),
                nn.BatchNorm2d(c1),
            )

            self.fire_h_small = nn.Conv2d(c1, c1, (1, 3), padding=(0, 1), groups=c1, bias=False)
            self.fire_v_small = nn.Conv2d(c1, c1, (3, 1), padding=(1, 0), groups=c1, bias=False)
            self.fire_h_large = nn.Conv2d(c1, c1, (1, 5), padding=(0, 4), dilation=(1, 2), groups=c1, bias=False)
            self.fire_v_large = nn.Conv2d(c1, c1, (5, 1), padding=(4, 0), dilation=(2, 1), groups=c1, bias=False)

            self.gate_local = nn.Conv2d(c1, 2, 1, bias=False)
            self.gate_global = nn.Conv2d(c1, 2, 1, bias=False)
            self.gate_bn = nn.BatchNorm2d(2)

            self.fusion_weights = nn.Parameter(torch.zeros(3))

        else:
            self.smoke_h1 = nn.Conv2d(c1, c1, (1, 11), padding=(0, 5), groups=c1, bias=False)
            self.smoke_v1 = nn.Conv2d(c1, c1, (11, 1), padding=(5, 0), groups=c1, bias=False)
            self.smoke_bn1 = nn.BatchNorm2d(c1)

            self.smoke_h2 = nn.Conv2d(c1, c1, (1, 21), padding=(0, 10), groups=c1, bias=False)
            self.smoke_v2 = nn.Conv2d(c1, c1, (21, 1), padding=(10, 0), groups=c1, bias=False)
            self.smoke_bn2 = nn.BatchNorm2d(c1)

            self.smoke_gate = nn.Conv2d(c1, 2, 1, bias=False)
            self.smoke_gate_bn = nn.BatchNorm2d(2)

        self.proj = nn.Conv2d(c1, c1, 1, bias=False)
        self.bn = nn.BatchNorm2d(c1)
        self.act = nn.SiLU(inplace=True)
        nn.init.zeros_(self.bn.weight)

    def forward(self, x):
        u = x

        ca_avg = x.mean(dim=(2, 3), keepdim=True)
        ca_max = x.amax(dim=(2, 3), keepdim=True)
        x_ca = x * self.ca_sigmoid(self.ca_avg_fc(ca_avg) + self.ca_max_fc(ca_max))

        if self.mode == 'fire':
            w = torch.softmax(self.fusion_weights, dim=0)

            local_peak = F.max_pool2d(x_ca, 3, stride=1, padding=1)
            local_mean = F.avg_pool2d(x_ca, 3, stride=1, padding=1)

            intensity = self.intensity_branch(local_peak)
            texture = self.texture_branch(x_ca)
            boundary = self.boundary_branch(x_ca - local_mean)

            x_e = (x_ca * (1.0 + intensity)) * w[0] + \
                  (x_ca * (1.0 + texture)) * w[1] + \
                  boundary * w[2]

            g = self.gate_bn(self.gate_local(x_e) + self.gate_global(x_e.mean(dim=(2, 3), keepdim=True)))
            g = torch.sigmoid(g)
            w_small, w_large = g[:, 0:1], g[:, 1:2]

            f = self.fire_base(x_e)

            attn_small = self.fire_h_small(f) + self.fire_v_small(f)
            attn_large = self.fire_h_large(f) + self.fire_v_large(f)

            attn = attn_small * w_small + attn_large * w_large

            if not self.training and getattr(self, "record_stats", False):
                gm = g.mean(dim=(2, 3))
                self.last_gate_mean = gm.mean(dim=0).detach()
                self.last_gate_std = gm.std(dim=0).detach() if gm.shape[0] > 1 else torch.zeros_like(gm[0])
                self.last_fusion = w.detach()

        else:
            s1 = self.smoke_v1(self.smoke_bn1(self.smoke_h1(x_ca)))
            s2 = self.smoke_v2(self.smoke_bn2(self.smoke_h2(x_ca)))

            sg = self.smoke_gate_bn(self.smoke_gate(x_ca))
            sg = torch.sigmoid(sg)

            attn = s1 * sg[:, 0:1] + s2 * sg[:, 1:2]

            if not self.training and getattr(self, "record_stats", False):
                sgm = sg.mean(dim=(2, 3))
                self.last_smoke_gate = sgm.mean(dim=0).detach()
                self.last_smoke_gate_std = sgm.std(dim=0).detach() if sgm.shape[0] > 1 else torch.zeros_like(sgm[0])

        return self.act(self.bn(self.proj(attn))) + u