import argparse,json,sys
from pathlib import Path
from . import workflow as w
from . import portable as fresh
from .report import generate, load, digest, require


def root_dir(value):
    p=Path(value).resolve()
    if not (p/'configs/source_audit.json').is_file():raise ValueError('run from the repository root or specify --repo')
    return p

def main(argv=None):
    p=argparse.ArgumentParser(prog='bw',description='Behavioral Widths: frozen paper workflow and finite width API');p.add_argument('--repo',default='.')
    sub=p.add_subparsers(dest='cmd',required=True)
    sub.add_parser('stages')
    q=sub.add_parser('verify');q.add_argument('--samples');q.add_argument('--raw-root');q.add_argument('--workspace')
    q=sub.add_parser('verify-checkpoints');q.add_argument('--models',default='models')
    q=sub.add_parser('download');q.add_argument('--models',default='models')
    q=sub.add_parser('prepare');q.add_argument('--workspace',required=True);q.add_argument('--raw-root')
    for command,choices in [('run',w.STAGES),('replay',w.REPLAY)]:
        q=sub.add_parser(command);q.add_argument('stage',choices=choices);q.add_argument('--workspace',required=True)
    q=sub.add_parser('report');q.add_argument('--output',default='results');q.add_argument('--workspace')
    q=sub.add_parser('figures');q.add_argument('--output',default='results/figures');q.add_argument('--workspace')
    q=sub.add_parser('reproduce',help='Run the full frozen paper workflow in a fresh workspace');q.add_argument('--workspace',default='runs/paper');q.add_argument('--models',default='models');q.add_argument('--python',help='Path to the pinned CUDA environment interpreter');q.add_argument('--through',choices=fresh.ORDER,help='Stop after this complete stage, then resume with the same command')
    q=sub.add_parser('preflight',help='Check checkpoint bytes and pinned CUDA runtime without inference');q.add_argument('--models',default='models');q.add_argument('--python')
    q=sub.add_parser('status');q.add_argument('--workspace',default='runs/paper')
    q=sub.add_parser('independent',help="Replay the paper's seven selected contexts with the separate checker");g=q.add_mutually_exclusive_group(required=True);g.add_argument('--workspace');g.add_argument('--raw-root');q.add_argument('--output',default='results/independent_certificates.json')
    sub.add_parser('demo')
    a=p.parse_args(argv)
    if a.cmd=='demo':
        from .widths import vector_width
        r=vector_width([[0],[0],[0]],[[0,0],[1,0],[.5,.8660254037844386]],0);print(json.dumps({k:v for k,v in r.items() if k not in ('pred','flows')},indent=2));return
    root=root_dir(a.repo)
    if a.cmd=='stages':print('\n'.join(w.STAGES));return
    if a.cmd=='verify':
        print(w.verify_sources(root));refs=load(root/'configs/reference_hashes.json')
        for name,h in refs.items():require(digest(root/name)==h,'reference digest '+name)
        print('reference file hashes:',len(refs))
        from .report import reaggregate,summaries
        r=reaggregate(summaries(root),load(root/'configs/v70_manifest.json'));print('summary reaggregation passed; primary:',r['nested']['primary'],len(r['positive_contexts']))
        if a.samples:print('raw sample member hashes:',w.verify_samples(root,a.samples))
        if a.raw_root:print('raw inventory matches:',w.verify_raw(root,a.raw_root))
        if a.workspace:print('fresh stage receipts verified:',fresh.verify_run(root,a.workspace))
    elif a.cmd=='verify-checkpoints':print('checkpoint files verified:',len(w.verify_checkpoints(root,a.models)))
    elif a.cmd=='download':print('checkpoint files verified:',len(w.download(root,a.models)))
    elif a.cmd=='prepare':w.verify_sources(root);print('prepared',w.prepare(root,a.workspace,a.raw_root))
    elif a.cmd in ('run','replay'):w.run_stage(root,a.workspace,a.stage,a.cmd=='replay')
    elif a.cmd=='reproduce':
        print(json.dumps(fresh.reproduce(root,a.workspace,a.models,a.python,a.through),indent=2))
    elif a.cmd=='preflight':
        w.verify_sources(root)
        info=fresh.runtime_probe(a.python or sys.executable,load(root/'configs/v63_manifest.json')['versions']);print(json.dumps(info,indent=2))
        print('checkpoint files verified:',len(w.verify_checkpoints(root,a.models)))
    elif a.cmd=='status':print(json.dumps(fresh.status(a.workspace),indent=2))
    elif a.cmd=='independent':fresh.independent(root,a.output,a.workspace,a.raw_root)
    elif a.cmd=='report':
        if a.workspace and (Path(a.workspace)/fresh.STATE).exists():
            fresh.verify_run(root,a.workspace,check_files=False,complete=True)
        generate(root,a.output,a.workspace);print('report written to',a.output,'(workspace results)' if a.workspace else '(recorded reference results)')
    elif a.cmd=='figures':
        if a.workspace and (Path(a.workspace)/fresh.STATE).exists():fresh.verify_run(root,a.workspace,check_files=False,complete=True)
        import subprocess
        command=[sys.executable,str(root/'figures/build_figures.py'),'--repo',str(root),'--output',a.output]
        if a.workspace:command+=['--workspace',a.workspace]
        subprocess.run(command,check=True)

if __name__=='__main__':main()
