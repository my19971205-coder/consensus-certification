"""Replicate the manuscript or run independent experiments without changing the archive."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / 'study'
REF = ROOT / 'reference'
KIT = STUDY / 'kit'
COMMANDS = ['replay','check','smoke','design','validate','rq1','rq2','rq3','rq4','case']


def integrity():
    manifest = (ROOT/'SHA256SUMS').read_text(encoding='utf8').splitlines()
    for line in manifest:
        expected, name = line.split('  ',1)
        p = ROOT/name
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != expected:
            raise SystemExit(f'Missing or changed release file: {name}')
    env = json.loads((REF/'synthetic/environment.json').read_text(encoding='utf8'))
    for group, folder in [('candidate_src', STUDY/'candidate'), ('protocol', KIT)]:
        for name,digest in env[group+'_sha256'].items():
            assert hashlib.sha256((folder/name).read_bytes()).hexdigest() == digest, name
    print(f'Integrity OK ({len(manifest)} files).', flush=True)


def run(script, *args, cwd=ROOT):
    print('Running',script.name, *args, flush=True)
    subprocess.run([sys.executable, '-u', script, *args], cwd=cwd, check=True)


def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def replay(out, exports):
    data = out/'data'
    data.mkdir()
    for script in ['optimization','synthetic','kunshan','width','margins','grid','cutoffs','tables']:
        run(ROOT/'analysis'/f'{script}.py',cwd=data)
    for script in ['rq1','figures','case']:
        run(ROOT/'plots'/f'plot_{script}.py',*(['--exports'] if exports else []),cwd=out)
    figs = {p.stem for p in (out/'figures').glob('*.pdf')}
    assert figs == {'optimization','certification','surplus','kunshan_rankings','kunshan_targets'}
    assert len(list((out/'tables').glob('*.csv'))) == 10


def design(out):
    inputs, protocol = out/'inputs', out/'protocol'
    run(KIT/'make_design.py','--candidate',STUDY/'candidate','--out',inputs)
    run(KIT/'audit_design_v2.py','--candidate',STUDY/'candidate','--inputs',inputs,'--out',protocol)
    for p in [KIT/'inputs/manifest.csv',*(KIT/'protocol').glob('*.csv')]:
        assert read(p) == read(out/p.relative_to(KIT)),p
    import numpy as np
    with np.load(inputs/'matrices.npz',allow_pickle=False) as a, np.load(KIT/'inputs/matrices.npz',allow_pickle=False) as b:
        assert set(a.files)==set(b.files) and len(a.files)==693
        for key in a.files:
            assert np.array_equal(a[key],b[key]),key
    print('Design, protocol and 693 matrices match.')


def timing(out, small):
    target = out/'timing'
    shutil.copytree(ROOT/'timing', target, ignore=shutil.ignore_patterns('output','__pycache__'))
    run(target/'run_rq1_fair.py',*(['--smoke'] if small else []),cwd=target)
    summary, = (target/'output').glob('*/summary.json')
    info = json.loads(summary.read_text(encoding='utf8'))
    assert info['status']=='PASS' and info['tasks']==(9 if small else 810),summary
    index = {(x['task_id'],x['method'],x['rep']):x for x in read(REF/'rq1/runs.csv')}
    actual = read(summary.parent/'runs.csv')
    if not small:
        assert len(actual)==len(index)==8988
    for x in actual:
        y = index[x['task_id'],x['method'],x['rep']]
        for k in ['status','target_status','steps','terminal_gc']:
            assert x[k]==y[k], (x['task_id'],k,x[k],y[k])


def compare(stage, results):
    if stage == 'case':
        for f in ['kunshan_recommended_adjustments','kunshan_12directed_bounds',
                  'kunshan_leave_one_expert_out','kunshan_threshold_sensitivity','kunshan_6pairs_table']:
            name = f+'.csv'
            assert read(results/name)==read(REF/'kunshan'/name),name
        print('Case recommendation, margins, target checks and deletions match.')
        return
    name = 'runs_'+stage+'.csv'
    original = read(REF/'synthetic'/name)
    new = read(results/name)
    def primary(x):
        return stage != 'rq2' or x['method'] != 'WC-U'
    def index(rows):
        a = {x['run_id']:x for x in rows if primary(x)}
        assert len(a)==sum(primary(x) for x in rows)
        return a
    a,b = index(original),index(new)
    assert a.keys()==b.keys(),list(a.keys()^b.keys())[:5]
    for key,x in a.items():
        fields = ['status','target_status','target_met','s_star','lower','upper','zero_witness']
        if x['stage']!='cert':
            fields += ['steps','cost','terminal_gc','independent_gain','interaction_gain']
        for k in fields:
            assert x[k]==b[key][k],(key,k,x[k],b[key][k])
    if stage=='rq2':
        bounds = {x['task_id']:x['lower'] for x in original if x['method']=='LD'}
        ablation = [x for x in new if x['method']=='WC-U']
        assert len({x['task_id'] for x in ablation}) == 18
        for x in ablation:
            assert x['status']=='timeout' or (x['status']=='ok' and x['lower']==bounds[x['task_id']])
        print('WC-U successful queries checked separately. Timeout count:',sum(x['status']=='timeout' for x in ablation))
    if stage in ['rq3','rq4']:
        import zipfile
        group = 'witnesses_'+stage
        with zipfile.ZipFile(REF/'synthetic'/(group+'.zip')) as saved:
            assert set(saved.namelist()) == {p.name for p in (results/group).glob('*.json')}
            for f in saved.namelist():
                assert json.loads((results/group/f).read_text(encoding='utf-8-sig')) == json.loads(saved.read(f)),f
            print(len(saved.namelist()), 'witness documents agree.')
    print(f'{len(a)} keyed comparisons passed. Wall times are excluded.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',nargs='?',default='replay',choices=COMMANDS)
    parser.add_argument('--out',type=Path,help='New or empty output directory')
    parser.add_argument('--exports',action='store_true',help='Also render SVG and PNG during replay')
    args = parser.parse_args()
    if not __debug__ or os.getenv('PYTHONOPTIMIZE','0') not in ('0',''):
        parser.error('Enable Python assertions.')
    if args.exports and args.stage!='replay':
        parser.error('--exports is for replay only')
    for key in ['OMP','OPENBLAS','MKL','BLIS','NUMEXPR']:
        os.environ[key+'_NUM_THREADS']='1'
    os.environ.update(VECLIB_MAXIMUM_THREADS='1', PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1')
    integrity()
    stage = args.stage
    if stage=='check':
        return
    out = (args.out or ROOT/'build'/stage).resolve()
    if args.out is None:
        n = 1
        while out.exists():
            n += 1
            out = ROOT/'build'/f'{stage}-{n}'
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error('Choose a fresh or empty output directory.')
    if any(out.is_relative_to(ROOT/p) for p in ['reference','timing','study','analysis','tests','plots','.git']):
        parser.error('Output cannot be inside source or reference directories.')
    out.mkdir(parents=True,exist_ok=True)
    print('Output:',out, flush=True)
    if stage=='replay':
        replay(out,args.exports)
    elif stage=='design':
        design(out)
    elif stage in ['rq1','smoke']:
        if stage=='smoke':
            run(ROOT/'tests/smoke.py')
        timing(out,stage=='smoke')
    else:
        dest = out/'results'
        if stage=='case':
            run(STUDY/'case_study/run_kunshan_case.py','--out',dest)
        else:
            run(STUDY/'generate.py',stage,dest)
        if stage!='validate':
            compare(stage,dest)
    (out/'SUCCESS.json').write_text(json.dumps({'stage':stage,'status':'PASS',
        'release_manifest_sha256':hashlib.sha256((ROOT/'SHA256SUMS').read_bytes()).hexdigest()},
        indent=2)+'\n',encoding='utf8')
    print(f'PASS {stage} | {out}')


if __name__ == '__main__':
    main()
