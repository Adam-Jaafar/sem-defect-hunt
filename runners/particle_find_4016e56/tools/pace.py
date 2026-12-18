"""Read only local rehearsal logs. No requests. Snapshot of team bests on 17 December."""
from pathlib import Path
import math,sys,json
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import run_scored
best={6:906.39,7:933.40,9:906.76,4:956.99,5:965.30}

def checks(t,target):
    return (1000*math.exp(-t/900), target*math.exp(t/900)/1000)

def summary(file,ver):
    print('Practice',ver,' | Dec 17 21:21 EST team snapshot | pre-submit estimate, not a score')
    print('task               correct  last s    q=1 cap   q to beat   review')
    lines=file.read_text().splitlines() if file.is_file() else []
    data=[]
    for line in lines:
        try:r=json.loads(line)
        except ValueError:continue
        if r.get('version')==ver and r.get('scored') is False:data.append(r)
    gains={1.:0.,.98:0.,.95:0.}
    used=[]
    for num,target in best.items():
        t=run_scored.ORDER[num-1]
        rows=[r for r in data if r.get('task')==t]
        if not rows:
            print(f'{num} {t:16}  -')
            continue
        r=rows[-1]
        count=sum(x.get('correct') is True for x in rows)
        s=r.get('seconds')
        if not isinstance(s,(int,float)) or not 0<s<=600:
            print(f'{num} {t:16}  {count}/{len(rows)}  unknown time')
            continue
        if r.get('correct') is not True:
            print(f'{num} {t:16}  {count}/{len(rows)}  {s:8.1f}  {0:8.1f}           -   incorrect or no verdict')
            continue
        cap,need=checks(s,target)
        mark='inspect logs'
        if r.get('correct') and r.get('sure') and not r.get('alarm') and not r.get('errors'):
            used.append(str(num))
            for q in gains:
                gains[q] += max(0.,q*cap-target)
            mark='compare more runs' if need<1 else 'too slow at this pace'
        print(f'{num} {t:16}  {count}/{len(rows)}  {s:8.1f}  {cap:8.1f}  {need:10.4f}   {mark}')
    ceiling=sum(max(0,checks(last['seconds'],v)[0]-v) for i,v in best.items()
                if (last:=next((x for x in reversed(data) if x.get('task')==run_scored.ORDER[i-1]),None))
                and last.get('correct') and not last.get('alarm') and not last.get('errors')
                and isinstance(last.get('seconds'),(int,float)) and 0<last['seconds']<=600)
    print(f'Including correct but uncertain answers, q=1 ceiling {8366.55+ceiling:.2f}, gain {ceiling:+.2f}.')
    print('Practice gives 0 points. q is unknown. Last clean, correct and sure result per task only.')
    if used:
        print('Illustrative totals at the last pace for tasks ' + ', '.join(used) + '. Other bests stay unchanged.')
        for q,gain in gains.items():
            print(f'q={q:.2f}    team {8366.55+gain:.2f}    gain {gain:+.2f}    vs third {8366.55+gain-8528.85:+.2f}')
        print('Assumes the same counted seconds, no alarms and correct answers. Real scores may differ.')
if __name__=='__main__':
    summary(ROOT/'outputs/rehearsal/results.jsonl',run_scored.version())
