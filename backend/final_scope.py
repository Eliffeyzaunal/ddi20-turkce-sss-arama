"""Optional reject-only gate; never changes frozen V15 ranking or default mode."""
import copy, hashlib, json, math, time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
MODE='Quality search V15 scope'
BASE='Quality search V15 auto'
POLICY=ROOT/'outputs/final_validation/scope_policy.json'
FROZEN=ROOT/'outputs/v15/config.json'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def candidates():
    yield dict(kind='off')
    for q in (.45,.55,.65,.70):
        for a in (.15,.25,.35,.45):
            for strong in (.75,.80,.85):
                for s in (.55,.60,.625,.65):
                    yield dict(kind='joint',q_min=q,anchor_min=a,q_strong=strong,support_min=s)

def accepts(response,policy):
    rows=response['results'][:5]
    if not rows:return False
    if policy['kind']=='off':return True
    # Same candidate must provide the evidence. An exact question is not discarded.
    for r in rows:
        if (r.get('question_char',0)>=.999 and r.get('question_word',0)>=.999
                and not r.get('context_warnings') and not r.get('intent_conflict')):
            return True
        q=float(r['question_semantic']);a=float(r['anchor_coverage']);s=float(r['support_score'])
        if not all(map(math.isfinite,(q,a,s))):continue
        if q>=policy['q_min'] and s>=policy['support_min'] and (a>=policy['anchor_min'] or q>=policy['q_strong']):return True
    return False

def choose(dev,cal):
    """Require every baseline-accepted development query to remain accepted.
    Only choose a policy using old development and calibration queries.
    """
    accepted=[r for r in dev if r['results']]
    if not accepted:raise ValueError('Development evidence missing')
    baseline=sum(not r['results'] for r in cal)
    grid=[]
    for p in candidates():
        lost=sum(not accepts(r,p) for r in accepted)
        rejected=sum(not accepts(r,p) for r in cal)
        grid.append(dict(policy=p,dev_lost=lost,cal_rejected=rejected,eligible=lost==0))
    good=[r for r in grid if r['eligible'] and r['cal_rejected']>baseline]
    # Prefer less restrictive thresholds in ties; off if no improvement.
    best=max(good,key=lambda r:(r['cal_rejected'],-sum(v for k,v in r['policy'].items() if k!='kind'))) if good else grid[0]
    return best,grid,baseline

def load():
    try:
        p=json.loads(POLICY.read_text(encoding='utf-8'))
        if (p['schema']!=1 or p['v15_config_sha256']!=sha(FROZEN) or p['gate_code_sha256']!=sha(Path(__file__)) or
                p['selected'] not in list(candidates()) or p['dev_lost']!=0 or p['dev_n']!=58 or p['cal_n']!=12 or
                (p['selected']['kind']!='off' and p['cal_rejected']<=p['baseline_cal_rejected'])):return None
        return p
    except (OSError,ValueError,KeyError,TypeError):return None

def apply(response,policy,k=5):
    result=copy.deepcopy(response);allowed=accepts(response,policy)
    result['method']=MODE;result['protocol']='V15 optional evidence gate (calibrated on old development)';result['scope_policy']=policy
    if response['results'] and not allowed:
        result.update(results=[],matched_count=0,abstained=True,reject_reason='scope_joint_evidence')
    else:result['results']=result['results'][:k]
    return result

def search(engine,q,k,domain='',topic='',strict=False):
    p=load()
    if p is None:raise RuntimeError('Run V15_KAPSAM_KALIBRE.bat first.')
    t=time.perf_counter();r=engine.search(q,BASE,max(k,5),domain,topic,strict);r=apply(r,p['selected'],k)
    r['elapsed_ms']=(time.perf_counter()-t)*1000
    return r
