"""Reproduce the research checks and figures without input from previous runs."""
from pathlib import Path
import os,subprocess,sys,platform,argparse
from importlib.metadata import version
root=Path(__file__).resolve().parent
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',BLIS_NUM_THREADS='1',PYTHONHASHSEED='0',PYTHONUTF8='1',MPLBACKEND='Agg')
env.pop('PYTHONOPTIMIZE',None)
def check(path,*args,log=None):
    f=root/path
    out=root/log if log else f.with_suffix('.txt')
    with out.open('w') as stream:
        r=subprocess.run([sys.executable,'-B',f.name,*args],cwd=f.parent,env=env,stdout=stream,stderr=subprocess.STDOUT)
    if r.returncode:
        print(out.read_text()[-1600:])
        raise RuntimeError(f'See {out}')
    print('OK',path,flush=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--reuse-axis',action='store_true',help='Only after an earlier complete axis/run.py run')
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    print(platform.python_version(),{i:version(i) for i in ['numpy','sympy','scipy','python-flint','matplotlib','mpmath']},flush=True)
    if not args.reuse_axis:
        check('axis/run.py','--workers',str(args.workers),log='axis/log.txt')
    if not (root/'axis/results/mesh.csv').is_file():raise RuntimeError('Missing fresh metric data')
    check('thermo/run.py')
    for test in ['exact','optics','projection','seed','finite','potentials']:
        check('cold/'+test+'.py')
    for test in ['inverse','sharp','static','axialcheck','coefficients','independent','finite_independent','potentials']:
        check('audit/'+test+'.py')
    check('tables.py')
    check('figures.py')
    print('All checks completed')
if __name__=='__main__':main()
