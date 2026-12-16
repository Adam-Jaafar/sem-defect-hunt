# Vendored unchanged from origin/jie-hackathon3 af56f8a src/sem_defect_hunt/decision.py (owner: Jie).
# Do not edit here; take a new copy when Jie updates it.
"""What to do next (owner: Jie). Decisions only: no image code and no microscope calls in this file.

The caller asks next() for an action, does it with the teammates' modules, and reports back:

    p = Policy(tiles, seconds=600, actions=150)            # tiles: search module
    while True:
        a = p.next(now=server_seconds_used, actions_left=...)
        if   a.do == 'look':    p.saw(a.tile, hits, sharp) # hits: [(x, y, score)], sharp: a number or None
        elif a.do == 'zoom':    p.checked(a.hit, verdict)  # verdict: 'yes' | 'no' | 'unclear', optional new position and value
        elif a.do == 'refocus': p.refocused(ok)
        elif a.do == 'answer':  submit(a.hit)              # or show it to a person
        elif a.do == 'stop':    nothing to answer with

Five ideas:
1. There is exactly ONE target. So the chances of all candidates, plus the chance that it lies in a tile not seen yet, add up to 1.
   A second good candidate lowers the chance of the first. A lone strong one needs no long search.
2. Next step = largest expected gain in the chance of being right per second.
3. Stop when one more step costs more than it can gain: score = 1000 * q * exp(-t / t_ref) with t_ref = 900 s, so 10 s cost 1.1 %.
4. A defect is alone. Three or more hits of one frame on one horizontal or vertical line are the edge of a pattern (lined_up()).
5. No answer scores 0, like a wrong one. So at the end of time or tiles the best candidate is given, marked sure=False.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field


@dataclass
class Hit:
    x: float
    y: float
    score: float                        # larger = more like the defect; only compared with other hits of the same task
    tile: int = -1
    zooms: int = 0
    factor: float = 1.                  # what zooming in has told us
    value: float | None = None          # a measurement, when the task asks for one
    last: str = ''                      # last verdict after zooming in: yes | unclear | no


def lined_up(hits, width=.35e-6, at_least=3):
    """For every (x, y, ...) of ONE frame: does it stand in a row or column of similar strength with others?"""
    out = []
    for h in hits:
        like = [o for o in hits if o[2] > .4 * h[2]]
        out.append(max(sum(abs(o[k] - h[k]) < width for o in like) for k in (0, 1)) >= at_least)
    return out


@dataclass
class Action:
    do: str                             # look | zoom | refocus | answer | stop
    tile: tuple | None = None
    hit: Hit | None = None
    sure: bool = False
    chance: float = 0.
    why: str = ''


@dataclass
class Policy:
    tiles: list                         # [(x, y)] in visiting order
    seconds: float = 600.
    actions: int = 150
    t_ref: float = 900.
    merge: float = 1.5e-6               # hits closer than this are the same object [m]
    look_s: float = 3.                  # first guesses, replaced by measured times
    zoom_s: float = 5.
    focus_s: float = 8.
    look_n: int = 1                     # actions that each step uses
    zoom_n: int = 2
    focus_n: int = 22                   # worst case: a sweep of 9 that has to be repeated once
    end_n: int = 12                     # kept for the last focus check, the last picture and the answer
    end_s: float = 8.
    zoom_focused: bool = False          # the first zoom also needs a focus sweep
    power: float = 4.5                  # how strongly the score separates target from clutter. Calibrate with practice runs
    typical: float = 15.                # score at which a hit counts as much as all unseen tiles together
    sure_at: float = .97
    crowd: float = 1.                   # how much equals of a hit lower its chance
    refused: float = 1.
    max_focus: int = 3
    look_twice: bool = False            # refocus and search again when nothing was found, also when every zoom is already in focus
    hits: list = field(default_factory=list)

    def __post_init__(self):
        self.todo, self.blurred, self.n_focus, self.ref, self.last = list(range(len(self.tiles))), [], 0, None, None
        self.total = max(1, len(self.tiles))

    # ---------------------------------------------------------------- belief
    def weight(self, h):
        # Hits that are as strong as many others are clutter, and every refused one says more about its equals.
        others = sum((1 + self.refused * (o.last == 'no')) for o in self.hits if o is not h and o.score > .8 * h.score
                     and (o.score < 1.6 * h.score or o.last == 'no'))
        return (max(h.score, 0.) / self.typical) ** self.power * h.factor / (1 + others) ** self.crowd

    def chances(self):
        """Chance of every hit, and of the target being in a tile that was not seen (or was blurred, or where it was missed)."""
        w = [self.weight(h) for h in self.hits]
        unseen = (len(self.todo) + .7 * len(self.blurred) + .05 * self.total) / self.total
        s = sum(w) + unseen
        return [a / s for a in w], unseen / s

    def best(self):
        c, _ = self.chances()
        return max(zip(c, self.hits), key=lambda q: q[0], default=(0., None))

    # ---------------------------------------------------------------- choice
    def next(self, now, actions_left):
        self.clock(now)
        c, unseen = self.chances()
        p, top = self.best()
        left = self.seconds - now
        zoom_n = self.zoom_n + (0 if self.zoom_focused else self.focus_n)
        if top and p >= self.sure_at and top.zooms == 0 and not self.blurred and self.fits(left, actions_left, self.zoom_s, zoom_n):
            # Nearly certain: the one check that is always made comes now. (Real pad-crack run: three more tiles were looked at first.)
            self.last = ('zoom', now)
            return Action('zoom', hit=top, chance=p, why=f'{100 * p:.0f} % likely')
        steps = []
        if self.blurred and self.n_focus < self.max_focus and self.fits(left, actions_left, self.focus_s + self.look_s, self.focus_n + self.look_n):
            steps.append((1., Action('refocus', why='the last frame was blurred')))        # everything after it depends on focus
        if self.todo and self.fits(left, actions_left, self.look_s, self.look_n):
            gain = unseen / len(self.todo)
            steps.append((gain / self.look_s, Action('look', tile=self.tiles[self.todo[0]], why=f'{100 * unseen:.0f} % not seen yet')))
        for q, h in zip(c, self.hits):
            if h.zooms < (3 if h.last == 'unclear' else 2) and q > .02 and self.fits(left, actions_left, self.zoom_s, zoom_n):
                # an unclear look leaves the question open, however likely the hit was before
                gain = q * (1 - q) * (1 if h.zooms == 0 else .3) if h.last != 'unclear' else .2 * q
                steps.append((gain / self.zoom_s, Action('zoom', hit=h, chance=q, why=f'{100 * q:.0f} % likely')))
        if steps:
            rate, a = max(steps, key=lambda s: s[0])
            # rule 3: each second costs p / t_ref. A first check of the winner is always made.
            if a.do == 'refocus' or top is None or top.zooms == 0 or rate > p / self.t_ref:
                if not (p >= self.sure_at and top.last == 'yes' and rate < 3 * p / self.t_ref):
                    self.last = (a.do, now)
                    return a
        if (top is None or top.last == 'no') and not self.n_focus and (self.look_twice or not self.zoom_focused) and self.fits(
                left, actions_left, self.focus_s + self.look_s, self.focus_n + self.look_n):
            self.blurred, self.last = [i for i in range(len(self.tiles)) if i not in self.todo], ('refocus', now)
            return Action('refocus', why='nothing found, so the search frames may have been blurred')
        if top is None:
            return Action('stop', why='no candidate')
        return Action('answer', hit=top, sure=bool(p >= self.sure_at and top.last == 'yes'), chance=p, why=f'{100 * p:.0f} % likely')

    def fits(self, left, actions_left, s, n):
        return left > s + self.end_s and actions_left >= n + self.end_n

    def room(self, now, actions_left):
        """Is there time and are there actions for one more look or zoom?"""
        return self.fits(self.seconds - now, actions_left, self.zoom_s, self.zoom_n)

    def clock(self, now):
        """Learn the real cost of each kind of step."""
        if self.last:
            do, t = self.last
            k = {'look': 'look_s', 'zoom': 'zoom_s', 'refocus': 'focus_s'}[do]
            setattr(self, k, .5 * getattr(self, k) + .5 * max(.2, now - t))
            self.last = None

    # ---------------------------------------------------------------- reports
    def saw(self, tile, hits, sharp=None):
        i = next(k for k in self.todo if self.tiles[k] == tile)
        self.todo.remove(i)
        if sharp is not None:
            if self.ref is not None and sharp < .5 * self.ref and self.n_focus < self.max_focus:
                self.blurred.append(i)                                                     # hits of a blurred frame are not used
                return
            self.ref = sharp if self.ref is None else max(self.ref, sharp)
        for h, row in zip(hits, lined_up(hits)):
            if row:
                continue
            h = Hit(float(h[0]), float(h[1]), float(h[2]), i)
            same = next((o for o in self.hits if math.hypot(o.x - h.x, o.y - h.y) < self.merge), None)
            if same is None:
                self.hits.append(h)
            elif same.zooms:
                same.score = max(same.score, h.score)                                      # the position from the zoomed frame is better
            elif h.score > same.score:
                same.x, same.y, same.score = h.x, h.y, h.score

    def refocused(self, ok=True):
        self.n_focus += 1
        self.todo = self.blurred + self.todo                                               # look at the blurred tiles again
        self.blurred, self.ref = [], None if ok else self.ref

    def search_was_blurred(self):
        """The fine focus turned out to be far from the one used for searching: look at the tiles again."""
        if self.n_focus < self.max_focus:
            self.n_focus += 1
            self.todo = list(range(len(self.tiles)))

    def checked(self, hit, verdict, x=None, y=None, value=None):
        self.zoom_focused = True
        hit.zooms += 1
        hit.last = verdict
        hit.factor *= {'yes': 8., 'unclear': .7, 'no': .08}[verdict]
        if verdict == 'yes' and x is not None:
            hit.x, hit.y = float(x), float(y)
        if value is not None:
            hit.value = float(value)
