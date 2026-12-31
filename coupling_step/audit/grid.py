from finish import *
import contextlib
root=Path(__file__).parent
def run():
    out=root/'data'
    out.mkdir(exist_ok=True)
    for j in (9,8,7,6,5,4,3,2,1):
        for n,l in ([(24,12),(30,16),(36,19),(42,21)] if j>=8 else [(24,12),(30,16)]):
            print(j,n,l,flush=True)
            q=j/10
            name=f'mix_{j}_{n}_{l}'
            with open(out/(name+'.txt'),'w') as f,contextlib.redirect_stdout(f):
                co,u,k=complete(q,n,l,1,True)
                test(q,co)
                np.savez(out/(name+'.npz'),coef=co,omega=u,kappa=k)
if __name__=="__main__":run()
