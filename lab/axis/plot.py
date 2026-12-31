"""Generate the manuscript figure directly from the two principal runs."""
from pathlib import Path
import tempfile, os, argparse, csv
ROOT=Path(__file__).resolve().parent
def read(folder,name):
    with (folder/(name+'.csv')).open() as fp:return list(csv.DictReader(fp))

def render(folder):
    with tempfile.TemporaryDirectory(dir=folder) as config:
        os.environ['MPLCONFIGDIR']=config
        import matplotlib as mpl
        mpl.use('Agg')
        from matplotlib import pyplot as plt
        from matplotlib.lines import Line2D
        import numpy as np
        mpl.rcParams.update({'pdf.fonttype':42,'font.size':9,'mathtext.fontset':'dejavusans',
                             'axes.spines.right':False,'axes.spines.top':False,
                             'axes.linewidth':.65,'axes.titleweight':'semibold',
                             'axes.edgecolor':'#6d7983','axes.labelcolor':'#21313e',
                             'xtick.color':'#364652','ytick.color':'#364652',
                             'text.color':'#172a39','lines.linewidth':1.3,
                             'xtick.labelsize':8,'ytick.labelsize':8})
        def key(r):return float(r['q']),int(r['n']),int(r['l']),int(r['order'])
        obs={(key(r),r['scheme']):r for r in read(folder,'mesh') if r['sector']=='both'}
        gap={key(r):r for r in read(folder,'schemes') if r['sector']=='both'}
        fig,axs=plt.subplots(2,2,figsize=(7.35,5.25))
        fig.subplots_adjust(left=.102,right=.984,bottom=.168,top=.928,wspace=.31,hspace=.52)
        blue,orange='#15638a','#bc511a'
        cold,warm='#694e88','#116c60'
        ll=[6,10,14,18,22]; nn=[16,24,32,40,48]; pp=[8,16,32,64,128]
        for ax in axs.flat:
            ax.set_yscale('log')
            ax.grid(axis='y',color='#d9e0e5',linewidth=.65)
            ax.tick_params(which='minor',length=0)
            ax.tick_params(which='major',length=3,pad=3)
            ax.set_axisbelow(True)
        a=axs[0,0]
        a.set_title('A   Axis trace and entropy  '+r'$q=0.99$',loc='left',size=10,pad=7)
        keys=[(.99,48,l,0) for l in ll]
        a.plot(ll,[float(obs[j,'odd']['twist_axis_sample']) for j in keys],color=cold,
               marker='s',ms=4,label=r'$\max_i |h_{\mathrm{odd}}(t_i,1)|$')
        a.plot(ll,[float(gap[j]['entropy']) for j in keys],color=warm,ls='--',
               marker='^',ms=4.5,label=r'$|S_{2,\mathrm{odd}}-S_{2,\mathrm{factored}}|$')
        a.set_xticks(ll)
        a.set_yticks(10.**np.arange(-16,-3,3))
        a.set_ylim(4e-18,1e-3)
        a.set_xlabel(r'Angular nodes per hemisphere $\ell$')
        a.set_ylabel('Absolute value')
        a.legend(frameon=False,loc='upper right',fontsize=8,borderpad=.12,handlelength=1.8)
        layouts=[(axs[0,1],ll,lambda q,l:(q,48,l,0),'B   Angular refinement',
                  r'Angular nodes per hemisphere $\ell$'),
                 (axs[1,0],nn,lambda q,n:(q,n,22,0),'C   Radial refinement',r'Radial nodes $n$'),
                 (axs[1,1],pp,lambda q,p:(q,48,22,p),'D   Source quadrature',r'Gauss order $p$')]
        for ax,vals,coords,title,label in layouts:
            ax.set_title(title,loc='left',size=10,pad=7)
            for q,c,ls in ((.9,blue,'--'),(.99,orange,'-')):
                for scheme in ('odd','factored'):
                    orig=scheme=='odd'
                    y=[float(obs[coords(q,k),scheme]['ricci_H']) for k in vals]
                    ax.plot(range(5),y,color=c,ls='none' if orig else ls,marker='o',
                            mfc='white' if orig else c,ms=6.7 if orig else 3.2,
                            mew=1 if orig else 0,zorder=3 if orig else 4)
            ax.set_xticks(range(5),vals)
            ax.set_xlabel(label)
            ax.set_ylabel('Max. Ricci residual')
            ax.set_xlim(-.18,4.18)
            if vals==nn:
                ax.set_ylim(1e-12,1.e-3);ax.set_yticks(10.**np.arange(-12,-2,2))
            else:
                ax.set_ylim(2e-11,1.e2);ax.set_yticks(10.**np.arange(-10,3,3))
        legend=[Line2D([],[],color=blue,ls='--',label=r'$q=0.90$'),
                Line2D([],[],color=orange,label=r'$q=0.99$'),
                Line2D([],[],ls='none',marker='o',ms=6.7,color='#344454',mfc='white',label='Odd basis'),
                Line2D([],[],ls='none',marker='o',ms=3.5,color='#344454',label='Factored basis')]
        fig.legend(handles=legend,loc='lower center',bbox_to_anchor=(.5,.008),ncol=4,frameon=False,
                   fontsize=8.5,columnspacing=2,handlelength=2,handletextpad=.55)
        fig.savefig(folder/'axis_refinement.pdf',metadata={'Title':'Axial interpolation and off-grid Ricci residual',
                    'CreationDate':None,'ModDate':None})
        plt.close(fig)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    render(parser.parse_args().out)
