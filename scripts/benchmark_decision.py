"""Compare ways to decide, without any image code.    python scripts/benchmark_decision.py [runs]

One target lies in one of the tiles. The detector gives it a score and also reports false hits. Zooming in gives the right verdict
most of the time. All error rates are assumptions, so several levels are shown. Score = 1000 * exp(-t / 900 s) when right, else 0.
"""
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sem_defect_hunt.decision import Policy  # noqa: E402

LEVELS = {'good detector': dict(target=30, false=.3, strength=8, miss=.02, zoom=.97),
          'average detector': dict(target=20, false=1.0, strength=9, miss=.05, zoom=.92),
          'weak detector': dict(target=14, false=2.0, strength=10, miss=.10, zoom=.85),
          'average, focus drifts': dict(target=20, false=1.0, strength=9, miss=.05, zoom=.92, drift=.12)}
COST = dict(look=(2.6, 1), zoom=(5., 2), refocus=(8., 10))


class World:
    def __init__(self, seed, n, target, false, strength, miss, zoom, drift=0.):
        r = self.r = np.random.default_rng(seed)
        self.n, self.zoom_ok, self.drift, self.t, self.a, self.blur = n, zoom, drift, 10., 12, False
        self.at = int(r.integers(n))
        self.hits = [[(i + (j + 1) / 50, (j + 1) / 50, float(strength * r.lognormal(0, .35))) for j in range(r.poisson(false))] for i in range(n)]
        if r.random() > miss:
            self.hits[self.at].append((self.at + .5, .5, float(target * r.lognormal(0, .35))))

    def pay(self, what):
        s, n = COST[what]
        self.t += s * self.r.uniform(.8, 1.4)
        self.a += n

    def look(self, i):
        self.pay('look')
        self.blur = self.blur or self.r.random() < self.drift
        return ([(x, y, s * .4) for x, y, s in self.hits[i]] if self.blur else self.hits[i]), (.3 if self.blur else 1.)

    def zoom(self, x):
        self.pay('zoom')
        true = abs(x - self.at - .5) < 1e-9
        good = self.r.random() < (.5 if self.blur else self.zoom_ok)
        return 'yes' if true == good else 'no'

    def refocus(self):
        self.pay('refocus')
        self.blur = False

    def score(self, x):
        return 1000 * math.exp(-self.t / 900) if x is not None and abs(x - self.at - .5) < 1e-9 and self.t < 600 and self.a <= 150 else 0.


def policy(w):
    p = Policy([(i, 0) for i in range(w.n)], merge=1e-6)
    while True:
        a = p.next(w.t, 150 - w.a)
        if a.do == 'look':
            p.saw(a.tile, *w.look(a.tile[0]))
        elif a.do == 'zoom':
            p.checked(a.hit, w.zoom(a.hit.x))
        elif a.do == 'refocus':
            w.refocus()
            p.refocused()
        else:
            return a.hit.x if a.hit else None


def first_confirmed(w):
    """Stop at the first hit that zooming in confirms (the rule of hunt_policy.py and of practice_task.py until now)."""
    seen = []
    for i in range(w.n):
        for h in sorted(w.look(i)[0], key=lambda h: -h[2])[:3]:
            if w.t > 580 or w.a > 145:
                break
            if w.zoom(h[0]) == 'yes':
                return h[0]
            seen.append(h)
    return max(seen, key=lambda h: h[2])[0] if seen else None


def best_after_all(w):
    """Look at everything, then take the highest score without zooming in."""
    h = [h for i in range(w.n) for h in w.look(i)[0]]
    return max(h, key=lambda h: h[2])[0] if h else None


def all_then_confirm(w):
    """Look at everything, then zoom in from the highest score down until one is confirmed."""
    h = sorted((h for i in range(w.n) for h in w.look(i)[0]), key=lambda h: -h[2])
    for q in h:
        if w.t > 580 or w.a > 145:
            break
        if w.zoom(q[0]) == 'yes':
            return q[0]
    return h[0][0] if h else None


WAYS = {'first confirmed hit': first_confirmed, 'all tiles, best score': best_after_all, 'all tiles, then confirm': all_then_confirm,
        'new policy': policy}

if __name__ == '__main__':
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
    for n in (2, 7, 12):
        for name, lv in LEVELS.items():
            print(f'\n{n} tiles, {name}\n{"":28s}right   score    time  actions')
            for k, f in WAYS.items():
                out = []
                for i in range(runs):
                    w = World(i, n, **lv)
                    s = w.score(f(w))
                    out.append((s > 0, s, w.t, w.a))
                m = np.mean(out, axis=0)
                print(f'{k:26s} {100 * m[0]:5.1f} %  {m[1]:6.0f} {m[2]:6.1f} s {m[3]:6.0f}')
