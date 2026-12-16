"""Repeat all tasks at lower detector gain on the same seeds."""

import collect_wide as co
from pathlib import Path

co.PREP = co.PREP.replace("contrast:50,brightness:0", "contrast:15,brightness:-12")
if __name__ == "__main__":
    root = Path("paired")
    with co.sync_playwright() as pw:
        b, p = co.launch(
            pw, False, "/tmp/chromium" if Path("/tmp/chromium").exists() else None
        )
        for t in (8, 7, 0, 1, 2, 3, 4, 5, 6):
            for n in range(co.TARGET[t]):
                name = "T%02d_%03d.json" % (t + 1, n + 1)
                if list(root.glob("*/" + name)):
                    continue
                co.sample(p, t, n, 173215, root)
        b.close()
