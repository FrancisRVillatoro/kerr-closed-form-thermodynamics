"""One-command fresh extraction. Write outputs only after all checks pass."""
import argparse, sys, os, tempfile
from pathlib import Path
sys.dont_write_bytecode=True
from experiment import ROOT, np, main as reconstruct
from operators import main as operators
from verify import main as verify
from plot import render
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    if args.workers<1:parser.error('workers must be positive')
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    import scipy,sympy,mpmath,flint
    print('Python',sys.version)
    for mod in (np,scipy,sympy,mpmath,flint):
        print(mod.__name__,mod.__version__)
    folder=args.out.resolve()
    folder.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        dest=Path(temp)
        reconstruct(dest,args.workers)
        operators(dest)
        verify(dest)
        render(dest)
        for src in sorted(dest.iterdir()):
            if src.is_file():os.replace(src,folder/src.name)
    print('Verified output',folder)
if __name__=='__main__':main()
