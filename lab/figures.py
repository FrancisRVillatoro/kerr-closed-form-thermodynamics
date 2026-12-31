from pathlib import Path
import numpy as np
import mpmath as mp
from cold import seed, optics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parent/'figures'
root.mkdir(exist_ok=True)
plt.rcParams.update({'font.size':9,'text.color':'#19354a','axes.labelcolor':'#19354a',
                     'font.family':'DejaVu Sans','axes.spines.right':False,
                     'axes.spines.top':False, 'pdf.fonttype':42, 'legend.fontsize':8,
                     'legend.frameon':False, 'xtick.labelsize':8,'ytick.labelsize':8,
                     'axes.titlesize':10,'axes.titleweight':'bold','axes.titlepad':9})
navy,sea,rust='#19354a','#007b76','#bb5424'
def make():
    f,axs=plt.subplots(1,2,figsize=(6.55,2.52),layout='constrained')
    for ax in axs:
        ax.grid(axis='y',color='#dfe6ea',linewidth=.65)
        ax.set_axisbelow(True)
        ax.spines[['left','bottom']].set_color('#90a1ac')
        ax.tick_params(color='#90a1ac')
    return f,axs
def save(f,name,data,head):
    f.savefig(root/(name+'.pdf'),metadata={'CreationDate':None,'ModDate':None})
    np.savetxt(root/(name+'.csv'),data,header=head,delimiter=',',comments='')
    plt.close(f)
mp.mp.dps=48
f,(l,r)=make()
s=np.geomspace(1,1e-4,350)
q=np.sqrt(1-s*s)
values=np.array([[73/3840,0]]+[seed.energies(mp.mpf(t)) for t in s[1:]],float)
for name,c,v,style in [('Total',navy,values.sum(1),'-'),('GB',sea,values[:,0],'--'),('CS',rust,values[:,1],'-.')]:
    l.plot(q,v,style,color=c,lw=1.6,label=name)
    r.loglog(s,(1+s)/s*v,style,lw=1.6,color=c)
l.legend(loc='upper left',ncol=1)
l.set(xlim=(0,1.025),ylim=(-.004,.16),xlabel=r'$q=|J_0|/m^2$',ylabel=r'$E_i$')
r.set(xlim=(1,1e-4),ylim=(.0005,3000),xlabel=r'$s=\sqrt{1-q^2}$',ylabel=r'$m^2 S_{2,i}^{M,J}/\pi$')
l.set_title('A   Scalar energies',loc='left')
r.set_title('B   Entropy at fixed charges',loc='left')
save(f,'energies',np.c_[q,s,values,(1+s[:,None])/s[:,None]*values],'q,s,E_GB,E_CS,entropy_GB_scaled,entropy_CS_scaled')
jet=optics.generate()
def trace(s,x):
    g,z,z2=jet(s,s,x)
    return 2*abs(z)**2-2*np.real(z2/np.conjugate(g)**3)
f,(l,r)=make()
x0=optics.bisect_positive(lambda x:optics.profile(x)[0])
_,V,W=optics.profile(x0)
slope=6*x0*(1-x0*x0)/(1+x0*x0)**4
pred=-(V+W/2)/slope
x=np.linspace(0,1,351)
u=optics.profile(x)[0]
l.axhline(0,color='#98a6b0',lw=.8)
l.axvline(x0,color='#98a6b0',lw=.8,ls=':')
l.plot(x,u,color=navy,lw=1.6,label=r'$U(x)$')
profiles=[]
for t,c,ls in [(.02,rust,'--'),(.005,sea,'-.')]:
    profiles.append((2*t)**2*trace(t,x))
    l.plot(x,profiles[-1],ls,color=c,lw=1.4,label=r'$s=%s$'%t)
l.set(xlim=(0,1),xlabel=r'$x=\cos\theta$',ylabel=r'$4s^2\,\mathcal{S}$')
l.set_title('A   Horizon null trace',loc='left')
l.legend(loc='lower right',borderaxespad=.12)
s=np.geomspace(.02,1e-7,29)
zeros=np.array([optics.bisect_positive(lambda x:trace(t,x)) for t in s])
rate=(zeros-x0)/(2*s)
r.semilogx(s,rate,'o-',markersize=3.0,lw=1.3,color=sea,label='Direct root')
r.axhline(pred,ls='--',color=navy,label='Leading shift')
r.set(xlim=(.022,8e-8),xlabel=r'$s$',ylabel=r'$(x_{\rm zero}-x_*)/(2s)$')
r.set_title('B   Drift of the positive root',loc='left')
r.legend(loc='best')
np.savetxt(root/'trace.csv',np.c_[x,u,*profiles],header='x,U,scaled_s002,scaled_s0005',delimiter=',',comments='')
save(f,'roots',np.c_[s,zeros,rate,x0*np.ones_like(s),pred*np.ones_like(s)],'s,zero,rate,xstar,limit')
print("zero, predicted rate, final rate",x0,pred,rate[-1])
assert abs(rate[-1]-pred)<2e-5
