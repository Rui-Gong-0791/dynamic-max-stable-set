import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def render(source, destination):
    with source.open(newline='') as stream:
        rows=list(csv.DictReader(stream))
    destination.mkdir(parents=True,exist_ok=True)
    methods=['alpha_pes','dlp','cdlp','dsrse_ratio','dsrse_weight','dsrse_adaptive',
             'cdsrse_ratio','cdsrse_weight','cdsrse_adaptive']
    values=[float(row[s+'_over_expected_stability']) for row in rows for s in methods]+[1.]
    low,high=min(values),max(values)
    pad=max(.025,.05*(high-low)); limits=(max(0.,low-pad),high+pad)
    plt.rcParams.update({'font.size':10,'axes.titlesize':12,'axes.labelsize':10,
                         'legend.fontsize':9,'pdf.fonttype':42,'ps.fonttype':42})
    settings=[('dense','long'),('dense','short'),('sparse','long'),('sparse','short')]
    def panel(ax,system,density,length):
        group=sorted([r for r in rows if r['density']==density and r['length']==length],
                     key=lambda r:(int(r['n_base']),int(r['m_base'])))
        if not group:
            ax.set_visible(False)
            return False
        x=list(range(len(group)))
        ax.plot(x,[1.]*len(x),color='black',linestyle='--',linewidth=1.6,label='Simulated expected stability number')
        bound='dlp' if system=='dsrse' else 'cdlp'
        for key,label,color,marker in [
            ('alpha_pes','Pessimistic value','#777777','s'),
            (bound,bound.upper()+' value','#7b3294','^'),
            (system+'_weight','Weight policy','#d97706','v'),
            (system+'_ratio','Ratio policy','#238443','D'),
            (system+'_adaptive','Adaptive LP policy','#2563eb','h')]:
            ax.plot(x,[float(r[key+'_over_expected_stability']) for r in group],label=label,
                    color=color,marker=marker,linewidth=1.6,markersize=4.5)
        ax.set(ylim=limits,xlabel='Base (n, m)',ylabel='Normalized class mean',
               title=system.upper()+': '+density+', '+length)
        ax.set_xticks(x)
        ax.set_xticklabels(['('+r['n_base']+','+r['m_base']+')' for r in group],rotation=35,ha='right')
        ax.grid(alpha=.18); ax.set_axisbelow(True)
        for spine in ('top','right'):
            ax.spines[spine].set_visible(False)
        return True
    for system in ('dsrse','cdsrse'):
        for density,length in settings:
            fig,ax=plt.subplots(figsize=(8,5.7))
            present=panel(ax,system,density,length)
            if present:
                ax.legend(loc='upper center',bbox_to_anchor=(.5,1.32),ncol=2,frameon=False)
                fig.subplots_adjust(top=.70,bottom=.21,left=.12,right=.98)
                base=destination/('plot_'+system+'_'+density+'_'+length+'_uniform')
                fig.savefig(str(base)+'.png',dpi=220)
                fig.savefig(str(base)+'.pdf')
            plt.close(fig)
        if all(any(r['density']==d and r['length']==l for r in rows) for d,l in settings):
            fig,axes=plt.subplots(2,2,figsize=(14,10))
            for ax,(density,length) in zip(axes.flat,settings):
                panel(ax,system,density,length)
            handles,labels=axes.flat[0].get_legend_handles_labels()
            fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,.99))
            fig.subplots_adjust(top=.88,bottom=.10,left=.08,right=.98,hspace=.52,wspace=.24)
            fig.savefig(destination/(system+'_all.png'),dpi=200)
            fig.savefig(destination/(system+'_all.pdf'))
            plt.close(fig)
    print('Matplotlib figures written:',destination,flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    render(args.input,args.output)
