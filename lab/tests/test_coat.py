import unittest

from lab.live.coat import coat


class FakeSess:
    def __init__(self, refuse_coat=False):
        self.r = {"vacuum": "vac", "coat": "none", "beam": True, "beamLevel": 1.0, "charging": True}
        self.refuse, self.log = refuse_coat, []

    def readouts(self):
        return dict(self.r)

    def wait(self, s):
        return {"readouts": dict(self.r)}

    def act(self, name):
        self.log.append(name)
        if name == "vent":
            self.r.update(vacuum="vented", beam=False, beamLevel=0.0)
        elif name == "pump":
            self.r.update(vacuum="vac")
        elif name == "beamOn":
            self.r.update(beam=True, beamLevel=1.0)

    def set(self, **k):
        self.log.append(("set", k))
        if "coat" in k and not self.refuse:
            self.r.update(coat=k["coat"], charging=False)


class TestCoat(unittest.TestCase):
    def test_coats_and_restores(self):
        s = FakeSess()
        out = coat(s)
        self.assertTrue(out["ok"])
        self.assertEqual(out["coat"], "c")
        self.assertEqual(s.r["vacuum"], "vac")
        self.assertTrue(s.r["beam"])
        self.assertEqual([x for x in s.log if isinstance(x, str)], ["vent", "pump", "beamOn"])

    def test_refused_coat_still_restores(self):
        s = FakeSess(refuse_coat=True)
        out = coat(s)
        self.assertFalse(out["ok"])
        self.assertEqual(out["why"], "the coat was refused")
        self.assertEqual(s.r["vacuum"], "vac")
        self.assertTrue(s.r["beam"])

    def test_already_coated_does_nothing(self):
        s = FakeSess()
        s.r["coat"] = "c"
        self.assertEqual(coat(s)["why"], "was coated")
        self.assertEqual(s.log, [])


if __name__ == "__main__":
    unittest.main()
