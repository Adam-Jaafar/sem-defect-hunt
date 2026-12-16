"""Decision module."""
import random
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import benchmark_decision as B  # noqa: E402
from sem_defect_hunt.decision import Hit, Policy  # noqa: E402

T = [(0., 0.), (1e-4, 0.), (2e-4, 0.)]


class Decisions(unittest.TestCase):
    def test_starts_by_looking(self):
        self.assertEqual(Policy(T).next(0, 150).do, 'look')

    def test_strong_lone_hit_is_checked_before_moving_on(self):
        p = Policy(T)
        p.saw(T[0], [(0., 0., 40)])
        self.assertEqual(p.next(3, 140).do, 'zoom')

    def test_nearly_certain_hit_is_checked_at_once(self):
        """Real pad-crack run: score 40 in tile 4 of 7, then tiles 5 to 7 were looked at before the check."""
        p = Policy([(i * 1e-4, 0.) for i in range(7)], look_s=1.)
        for i in range(4):
            p.saw(p.tiles[i], [(0., 0., 40)] if i == 3 else [])
        self.assertEqual(p.next(20, 80).do, 'zoom')

    def test_confirmed_strong_hit_is_answered_without_seeing_the_rest(self):
        p = Policy(T)
        p.saw(T[0], [(0., 0., 40)])
        p.checked(p.next(3, 140).hit, 'yes', 1e-7, 0.)
        a = p.next(8, 138)
        self.assertEqual((a.do, a.sure, a.hit.x), ('answer', True, 1e-7))

    def test_weak_confirmed_hit_does_not_end_the_search(self):
        """The old rule stopped here. A design feature that looks like a defect would be answered."""
        p = Policy(T)
        p.saw(T[0], [(0., 0., 9)])
        p.checked(p.hits[0], 'yes')
        self.assertEqual(p.next(8, 138).do, 'look')

    def test_second_candidate_lowers_the_first(self):
        p = Policy(T)
        p.saw(T[0], [(0., 0., 20)])
        one = p.best()[0]
        p.saw(T[1], [(1e-4, 0., 20)])
        self.assertLess(p.best()[0], one)

    def test_refused_hit_gives_way(self):
        p = Policy(T[:1])
        p.saw(T[0], [(0., 0., 30), (2e-5, 0., 25)])
        p.checked(p.hits[0], 'no')
        self.assertEqual(p.next(5, 140).hit.x, 2e-5)

    def test_blurred_frame_means_refocus_and_look_again(self):
        p = Policy(T)
        p.saw(T[0], [], sharp=1.)
        p.saw(T[1], [(1e-4, 0., 50)], sharp=.2)
        self.assertEqual((p.next(6, 140).do, len(p.hits)), ('refocus', 0))
        p.refocused()
        self.assertEqual(p.next(14, 130).tile, T[1])

    def test_out_of_time_or_actions_gives_the_best_guess(self):
        for now, left in ((596, 100), (100, 1)):
            p = Policy(T)
            p.saw(T[0], [(0., 0., 12)])
            a = p.next(now, left)
            self.assertEqual((a.do, a.sure), ('answer', False))

    def test_nothing_found(self):
        p = Policy(T[:1])
        p.saw(T[0], [])
        self.assertEqual(p.next(5, 140).do, 'refocus')            # perhaps the picture was blurred: look once more
        p.refocused()
        self.assertEqual(p.next(15, 115).do, 'look')
        p.saw(T[0], [])
        self.assertEqual(p.next(20, 114).do, 'stop')

    def test_hits_in_a_row_are_an_edge(self):
        """Simulated wire runs: a dozen equal hits at one x were the edge of the wires, and hid the real break."""
        p = Policy(T)
        p.saw(T[0], [(5e-6, k * 1e-6, 25) for k in range(12)] + [(9e-6, 3.4e-6, 12)])
        self.assertEqual([(h.x, h.score) for h in p.hits], [(9e-6, 12)])

    def test_two_equal_hits_are_kept(self):
        p = Policy(T)
        p.saw(T[0], [(5e-6, 0., 25), (5e-6, 9e-6, 25)])
        self.assertEqual(len(p.hits), 2)

    def test_search_again_when_the_search_focus_was_wrong(self):
        p = Policy(T)
        for x in T:
            p.saw(x, [(x[0], 0., 12)] if x == T[0] else [])
        p.checked(p.hits[0], 'no')
        p.search_was_blurred()
        self.assertEqual(p.next(30, 110).do, 'look')

    def test_same_object_in_two_tiles_counts_once(self):
        p = Policy(T)
        p.saw(T[0], [(5e-5, 0., 20)])
        p.saw(T[1], [(5.05e-5, 0., 22)])
        self.assertEqual((len(p.hits), p.hits[0].score), (1, 22))

    def test_always_ends_within_the_budget(self):
        rnd = random.Random(0)
        for _ in range(300):
            n = rnd.randint(1, 30)
            p, t, left = Policy([(i * 1e-4, 0.) for i in range(n)]), 0., 150
            for step in range(400):
                a = p.next(t, left)
                if a.do in ('answer', 'stop'):
                    break
                t += rnd.uniform(.5, 60)
                left -= {'look': 1, 'zoom': 2, 'refocus': 10}[a.do]
                self.assertGreaterEqual(left, 1)
                if a.do == 'look':
                    p.saw(a.tile, [(rnd.random(), rnd.random(), rnd.uniform(0, 60)) for _ in range(rnd.randint(0, 6))], rnd.choice([None, .1, 1., 2.]))
                elif a.do == 'zoom':
                    p.checked(a.hit, rnd.choice(['yes', 'no', 'unclear']))
                else:
                    p.refocused(rnd.random() < .7)
            else:
                self.fail('did not end')

    def test_better_than_stopping_at_the_first_confirmed_hit(self):
        for n in (7, 12):
            for lv in B.LEVELS.values():
                s = {k: np.mean([(lambda w: w.score(f(w)))(B.World(9000 + i, n, **lv)) for i in range(300)])
                     for k, f in (('old', B.first_confirmed), ('new', B.policy))}
                self.assertGreater(s['new'], s['old'])


class ReviewCases(unittest.TestCase):
    """Counterexamples found in an independent review."""

    def test_new_survey_must_not_inherit_precision(self):
        p = Policy([(0., 0.), (1e-5, 0.)])
        p.saw(p.tiles[0], [(0., 0., 40.)])
        p.checked(p.hits[0], "yes", .1e-6, 0.)
        p.saw(p.tiles[1], [(1.3e-6, 0., 41.)])
        a = p.next(32, 120)
        self.assertFalse(a.sure and abs(a.hit.x - .1e-6) > .6e-6, "A survey moved a verified point by more than the wire tolerance")

    def test_ambiguous_last_frame_needs_recheck(self):
        p = Policy([(0., 0.)])
        p.saw(p.tiles[0], [(0., 0., 40.)])
        p.checked(p.hits[0], "yes")
        p.checked(p.hits[0], "unclear")
        self.assertFalse(p.next(32, 120).sure)

    def test_budget_reserves_zoom_focus(self):
        p = Policy([(0., 0.)])
        p.saw(p.tiles[0], [(0., 0., 40.)])
        a = p.next(100, 8)
        self.assertNotEqual(a.do, "zoom", "Only 8 writes left. Reserve focus, final view and answer.")


if __name__ == '__main__':
    unittest.main()
