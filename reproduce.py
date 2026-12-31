"""Run in a working copy. Generated files there will be replaced."""
import subprocess,sys,argparse,os
from pathlib import Path
root=Path(__file__).resolve().parent
def run(script,log,*args):
    f=root/script
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",OMP_NUM_THREADS="1",PYTHONHASHSEED="0",PYTHONUTF8="1",MPLBACKEND="Agg")
    env.pop('PYTHONOPTIMIZE',None)
    print("Running",script,"(see",log+")",flush=True)
    with (root/log).open("w") as out:
        subprocess.run([sys.executable,"-B",f.name,*args],cwd=f.parent,stdout=out,stderr=subprocess.STDOUT,env=env,check=True)
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--workers',type=int,default=3)
    args=p.parse_args()
    run('lab/run.py','lab/verification.txt','--workers',str(args.workers))
    run('extra/ritz.py','extra/ritz.txt')
    run('extra/verify.py','extra/verify.txt')
    print((root/'extra/verify.txt').read_text())
    run('coupling_step/check.py','coupling_step/results/check.txt','--rebuild')
    print((root/'coupling_step/results/check.txt').read_text())
    print('All checks completed.')
