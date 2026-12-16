"""Two-panel coverage experiment on the same nine seeds as refined blind search.

The search controller may use both native 1270 µm scans and does not know any
target geometry. Only one region is pursued per task. The standalone evaluator
initializes the column. This diagnostic does not test initial alignment.
"""

from time import perf_counter
from .refined import Agent as Refined
from ..v5.policy import write_json


class TwoPanel(Refined):
    def begin(self, sample, start, stig=False):
        self.sample = sample
        self.maps.clear()
        self.shared.clear()
        self.regions = 1
        y = 150 if start[1] > 0 else -150
        self.first = self.log.record(self.camera.acquire(0, y, 1270), "survey", sample)
        self.other = self.log.record(
            self.camera.acquire(0, -y, 1270), "supplement", sample
        )
        self.survey = self.first

    def inspect(self, task):
        begin = perf_counter()
        options = []
        for f in [self.first, self.other]:
            self.survey = f
            ranked, cost = self.rank(f, task, self.schedule[task][0])
            options.append((ranked[0]["priority"] if ranked else -1, f, ranked, cost))
        options.sort(key=lambda r: -r[0])
        self.survey = options[0][1]
        result = super().inspect(task)
        result["steps"][0]["timing"]["panel_selection"] = sum(
            sum(z[3].values()) for z in options
        )
        result["steps"].insert(
            0,
            dict(
                frame=options[1][1]["id"],
                reused=True,
                candidates=options[1][2],
                timing={},
                decision="other panel",
            ),
        )
        result["wall_s"] = perf_counter() - begin
        write_json(self.log.folder / "tasks.json", self.log.results)
        return result
