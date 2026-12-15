"""Run only locally. Run in a new, empty working directory, with optional weights and captures."""
import sys,argparse,subprocess,os
from pathlib import Path
os.environ.update(OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
code=Path(__file__).resolve().parent
def run(script,*args):
    subprocess.run([sys.executable,str(code/script),*args],check=True)
parser=argparse.ArgumentParser()
parser.add_argument('--train',action='store_true',help='Train the JEPA and six segmentation networks in an empty directory.')
parser.add_argument('--sandbox-crops',action='store_true',help='Include the saved public-specimen scans in captures/ and build the visual review.')
args=parser.parse_args()
if Path('work').exists() or Path('results/trials.csv').exists():raise SystemExit('Use a new directory to avoid mixing caches or replacing results.')
Path('results').mkdir(exist_ok=True)
if args.train and Path('weights').exists():raise SystemExit('Choose a directory without weights before training.')
if not args.train and not Path('weights/pre_43.pt').is_file():raise SystemExit('Copy weights here or pass --train.')
splits=['nullval','test','stress','blank']
run('scenes.py',*(['self','train'] if args.train else []),'dev',*splits)
if args.sandbox_crops:
    run('transfer.py');splits+=['composite','control']
tags=[t+'_'+str(s) for t in ['base','pre'] for s in (17,29,43)]
if args.train:run('train.py','jepa','nav',*tags)
for tag in ['cv','nav']+tags:run('infer.py',tag,*splits)
run('evaluate.py');run('verify.py');run('latency.py')
if args.sandbox_crops:
    run('fieldcheck.py')
    run('review.py',*splits[1:]);run('review.py')
