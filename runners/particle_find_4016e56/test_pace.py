import tempfile,io,contextlib,json,unittest
from pathlib import Path
from tools.pace import summary
class Pace(unittest.TestCase):
    def test_only_current_clean_latest_results(self):
        base=dict(version='v',task='track-crack',sure=True,correct=True,seconds=22,scored=False)
        rows=[base,dict(base,version='old'),dict(base,scored=True),dict(base,task='track-short',sure=False),
              dict(base,task='cone-angle',alarm=True),dict(base,task='particle-size',errors=['x']),
              dict(base,task='particle-find'),dict(base,task='particle-find',correct=False)]
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/'r.jsonl'
            f.write_text('\n'.join(map(json.dumps,rows)))
            out=io.StringIO()
            with contextlib.redirect_stdout(out):summary(f,'v')
            self.assertIn('for tasks 6. Other',out.getvalue())
            self.assertIn('1/2',out.getvalue())
            self.assertEqual(out.getvalue().count('vs third'),3)
