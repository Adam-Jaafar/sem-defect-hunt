"""unet.py - small U-Net for SEM feature/defect segmentation (PyTorch).
Classes: 0 background, 1 pattern edges/features, 2 defect (particle, crack, gap, missing pattern).
Training data: sandbox sessions (POST /v1/sessions, all specimens and seeds). Labels come from
  (a) the classical detectors (blobs.py, big.py) as pseudo-labels, plus
  (b) a periodicity residual (FFT notch) for the patterned areas.
Then refine on hand-checked crops. Inference returns one mask per class and connected components
with their pixel centroids, which agent.py turns into stage coordinates.
"""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, cv2

def block(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True),
                                       nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True))
class UNet(nn.Module):
    def __init__(s, ch=(16, 32, 64, 128), ncls=3):
        super().__init__()
        s.down = nn.ModuleList(); i = 1
        for c in ch: s.down.append(block(i, c)); i = c
        s.mid = block(ch[-1], ch[-1] * 2)
        s.up = nn.ModuleList(); s.dec = nn.ModuleList(); i = ch[-1] * 2
        for c in reversed(ch): s.up.append(nn.ConvTranspose2d(i, c, 2, 2)); s.dec.append(block(2 * c, c)); i = c
        s.out = nn.Conv2d(ch[0], ncls, 1)
    def forward(s, x):
        sk = []
        for d in s.down: x = d(x); sk.append(x); x = F.max_pool2d(x, 2)
        x = s.mid(x)
        for u, d, k in zip(s.up, s.dec, reversed(sk)): x = d(torch.cat([u(x), k], 1))
        return s.out(x)

def prep(im):   # float [0,1] HxW -> 1x1xHxW, median-filtered (scan dashes), zero mean / unit variance
    m = cv2.medianBlur((np.clip(im, 0, 1) * 255).astype(np.uint8), 3).astype(np.float32)
    m = (m - m.mean()) / (m.std() + 1e-6)
    return torch.from_numpy(m)[None, None]

def pseudo_label(im):
    from blobs import blobs
    lab = np.zeros(im.shape, np.int64)
    e = cv2.Canny((np.clip(im, 0, 1) * 255).astype(np.uint8), 40, 120); lab[e > 0] = 1
    for b in blobs(im)[:5]:
        cv2.circle(lab, (int(b["u"]), int(b["v"])), max(2, int(max(b["w"], b["h"]) / 2)), 2, -1)
    return lab

def train(images, labels, epochs=30, crop=256, dev="cuda" if torch.cuda.is_available() else "cpu"):
    net = UNet().to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3)
    w = torch.tensor([1., 2., 20.], device=dev)          # defects are rare
    for ep in range(epochs):
        for im, lb in zip(images, labels):
            H, W = im.shape; y = np.random.randint(0, H - crop); x = np.random.randint(0, W - crop)
            a = prep(im[y:y + crop, x:x + crop]).to(dev); t = torch.from_numpy(lb[y:y + crop, x:x + crop])[None].to(dev)
            if np.random.rand() < .5: a, t = a.flip(-1), t.flip(-1)
            loss = F.cross_entropy(net(a), t, weight=w); opt.zero_grad(); loss.backward(); opt.step()
        print("epoch", ep, float(loss))
    return net

@torch.no_grad()
def detect(net, im, cls=2, minA=6):
    H, W = im.shape; ph, pw = (-H) % 16, (-W) % 16
    a = F.pad(prep(im), (0, pw, 0, ph), mode="reflect")
    p = net.eval()(a).softmax(1)[0, cls, :H, :W].numpy()
    n, lab, st, cen = cv2.connectedComponentsWithStats((p > 0.5).astype(np.uint8))
    return sorted([dict(u=float(cen[i][0]), v=float(cen[i][1]), w=int(st[i][2]), h=int(st[i][3]), a=int(st[i][4]),
                        score=float(p[lab == i].mean())) for i in range(1, n) if st[i][4] >= minA], key=lambda d: -d["a"] * d["score"])
