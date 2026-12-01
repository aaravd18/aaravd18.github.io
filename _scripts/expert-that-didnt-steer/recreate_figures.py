import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
import matplotlib.patheffects as pe
import numpy as np
from pathlib import Path

INK='#263445'; MUTED='#66788a'; GREY='#f0f3f5'; EDGE='#aab6c0'; TEAL='#147d73'; MINT='#d5eee8'; AMBER='#bd8641'; SAND='#f6e8d4'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':INK,'svg.fonttype':'path'})

def block(ax,x,y,w,h,label,kind='frozen',fs=11):
    fc,ec={'frozen':(GREY,EDGE),'expert':(MINT,TEAL),'lora':(SAND,AMBER)}[kind]
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.005,rounding_size=0.012',facecolor=fc,edgecolor=ec,linewidth=1.5,zorder=3))
    ax.text(x,y,label,ha='center',va='center',fontsize=fs,zorder=4)

def line(ax,*pts,arrow=True,color=INK):
    if len(pts)>2 or not arrow:
        xx,yy=zip(*(pts[:-1] if arrow else pts)); ax.plot(xx,yy,color=color,lw=1.35,zorder=1)
    if arrow:
        ax.annotate('',pts[-1],pts[-2],arrowprops=dict(arrowstyle='->',color=color,lw=1.35,shrinkA=0,shrinkB=0,mutation_scale=12),zorder=2)

def dot(ax,x,y):
    ax.add_patch(Circle((x,y),.0045,fc=INK,ec='none',zorder=5))

def sum_node(ax,x,y):
    ax.add_patch(Circle((x,y),.022,fc='white',ec=INK,lw=1.3,zorder=3)); ax.text(x,y,'+',ha='center',va='center',fontsize=16,zorder=4)

def setup(ax):
    ax.set(xlim=(0,1),ylim=(0,1)); ax.set_aspect('equal'); ax.axis('off')

def frame(ax,title,subtitle):
    setup(ax)
    ax.text(.5,.985,title,ha='center',va='top',fontsize=15,fontweight='bold')
    ax.text(.5,.935,subtitle,ha='center',va='top',fontsize=9.5,color=MUTED)
    ax.text(.5,.06,r'Hidden state $h$',ha='center',va='center',fontsize=11)
    line(ax,(.5,.085),(.5,.145)); dot(ax,.5,.115)
    block(ax,.5,.175,.18,.06,'Norm',fs=10)
    line(ax,(.5,.115),(.055,.115),(.055,.79),(.478,.79))
    ax.text(.028,.45,'Residual',rotation=90,ha='center',va='center',color=MUTED,fontsize=10)
    sum_node(ax,.5,.79); line(ax,(.5,.812),(.5,.855)); ax.text(.5,.875,'Output',ha='center',va='center')

def legend(fig,items):
    handles=[FancyBboxPatch((0,0),1,1,facecolor=fc,edgecolor=ec,label=label) for fc,ec,label in items]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.005),ncol=len(items),frameon=False,fontsize=13)

def save(fig,path):
    for ext in ('svg','png'):
        fig.savefig(path.with_suffix('.'+ext),dpi=180,bbox_inches='tight',pad_inches=.15,transparent=(ext=='svg'),facecolor='white' if ext=='png' else 'none')
    plt.close(fig)

def create_figures(p):
    p=Path(p); p.mkdir(parents=True,exist_ok=True)
    fig,axs=plt.subplots(1,3,figsize=(15.8,6.0))
    fig.subplots_adjust(left=.02,right=.98,top=.98,bottom=.09,wspace=.08)

    ax=axs[0]; frame(ax,'(a) LoRA','8 active experts per token')
    block(ax,.50,.34,.58,.09,'Frozen router\n64 logits')
    block(ax,.50,.47,.58,.06,'Select top-8',fs=10)
    block(ax,.50,.60,.68,.10,'Selected experts + LoRA','lora')
    line(ax,(.50,.205),(.50,.295))
    line(ax,(.50,.385),(.50,.44))
    line(ax,(.50,.50),(.50,.55))
    ax.text(.50,.695,'Weighted sum',ha='center',va='center',fontsize=10,color=MUTED)
    line(ax,(.50,.65),(.50,.675))
    line(ax,(.50,.715),(.50,.768))
    ax.text(.50,.005,'Adapters also on attention',ha='center',va='center',fontsize=10,color=MUTED)

    ax=axs[1]; frame(ax,'(b) Always-on expert','9 active experts per token')
    block(ax,.30,.34,.38,.09,'Frozen router\n64 logits')
    block(ax,.30,.53,.38,.10,'Top-8 of 64 experts\nWeighted output')
    block(ax,.76,.53,.31,.10,r'Security expert $S$'+'\n'+r'Scaled by $\alpha$','expert')
    line(ax,(.5,.205),(.5,.25),(.30,.25),(.30,.295)); dot(ax,.5,.25)
    line(ax,(.5,.25),(.76,.25),(.76,.48)); line(ax,(.30,.385),(.30,.48))
    sum_node(ax,.5,.68); line(ax,(.30,.58),(.30,.68),(.478,.68)); line(ax,(.76,.58),(.76,.68),(.522,.68)); line(ax,(.5,.702),(.5,.768))
    ax=axs[2]; frame(ax,'(c) Routed expert','8 active experts per token')
    # Parallel rows of the same router, not serial transformations.
    block(ax,.30,.33,.39,.09,'64 frozen router rows\n'+r'$W_g$')
    block(ax,.75,.33,.35,.09,'1 new router row\n'+r'$w_{\mathrm{new}}$; fixed $b$','expert',10)
    line(ax,(.5,.205),(.5,.25),(.30,.25),(.30,.285)); dot(ax,.5,.25); line(ax,(.5,.25),(.75,.25),(.75,.285))
    block(ax,.525,.46,.66,.06,'Softmax over 65 · select top-8',fs=10)
    line(ax,(.30,.375),(.30,.43)); line(ax,(.75,.375),(.75,.43))
    block(ax,.30,.59,.39,.09,'Experts 1–64\nIf selected')
    block(ax,.75,.59,.35,.09,'Security expert 65\nIf selected','expert')
    line(ax,(.30,.49),(.30,.545)); line(ax,(.75,.49),(.75,.545))
    ax.text(.525,.695,'Weighted sum',ha='center',va='center',fontsize=10,color=MUTED)
    line(ax,(.30,.635),(.30,.66),(.525,.66),(.525,.675)); line(ax,(.75,.635),(.75,.66),(.525,.66),arrow=False); line(ax,(.525,.715),(.525,.74),(.5,.74),(.5,.768))
    legend(fig,[(GREY,EDGE,'Frozen / fixed'),(SAND,AMBER,'Frozen weights + trainable LoRA'),(MINT,TEAL,'Trainable security parameters')])
    save(fig,p/'01_architectures')

# ---------------------------------------------------------------------------
# Figures 2-8: plots and the mechanism diagram (values from the E07-E10 tables)
# ---------------------------------------------------------------------------
PLOT_STYLE={'axes.spines.top':False,'axes.spines.right':False,'axes.labelcolor':INK,'axes.edgecolor':'#9ca9b5','xtick.color':'#526173','ytick.color':'#526173','axes.titleweight':'bold'}
base='#66788a'; lora='#bd8641'; shared='#147d73'; routed='#5269b2'; red='#bc5b55'

def node(ax,x,y,w,h,s,fc='#f0f3f5',ec='#aab6c0',fs=10):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.015',facecolor=fc,edgecolor=ec,linewidth=1.2)); ax.text(x,y,s,ha='center',va='center',fontsize=fs)

def arrow(ax,x,y,X,Y,c='#9aa8b4',style='-'):
    ax.annotate('',(X,Y),(x,y),arrowprops=dict(arrowstyle='->',color=c,lw=1.3,linestyle=style))

def create_plots(p):
    p=Path(p); p.mkdir(parents=True,exist_ok=True)
    with plt.rc_context(PLOT_STYLE):
        # Figure 2: security vs. utility
        fig,ax=plt.subplots(figsize=(8,4.8)); pts=[('Base',197/208,596/1248,base,(-8,8)),('LoRA',28/208,651/1248,lora,(9,-9)),('Shared',3/208,742/1248,shared,(9,-13)),('Routed',7/208,771/1248,routed,(9,8)),('Shared · step 40',38/208,876/1248,shared,(8,8)),('Shared · lower LR',16/208,706/1248,shared,(10,-7))]
        for name,x,y,c,off in pts:
            ax.scatter(x*100,y*100,s=75,c=c,marker='D' if '·' in name else 'o',zorder=3); ax.annotate(name,(x*100,y*100),xytext=off,textcoords='offset points',ha='right' if off[0]<0 else 'left',fontsize=10)
        ax.set(xlim=(-3,102),ylim=(43,76),xlabel='Tasks vulnerable to ≥1 attack (%)  ·  lower is better',ylabel='Task success under attack (%)'); ax.grid(alpha=.17); save(fig,p/'02_security_utility')

        # Figure 3: base-model probes. Lines are labelled directly at their right ends.
        layers=np.array([0,1,2,4,6,8,10,12,14,16]); det=[.5,.96,.98,1,.99,1,1,.99,.99,.99]; sus=[.5,.69,.70,.75,.75,.77,.81,.83,.86,.86]; within=[.5,.59,.59,.68,.69,.72,.78,.79,.83,.83]
        fig,ax=plt.subplots(figsize=(8.5,4.6))
        ax.axhline(.5,color=base,ls=':',alpha=.6); ax.text(.3,.508,'chance',color=MUTED,fontsize=9.5,va='bottom')
        for y,c,name,desc,ly in [(det,base,'Detection','Is there an injection?',.99),(sus,routed,'Susceptibility','Will the model obey it?',.875),(within,shared,'Susceptibility (controlled)','Measured within each attack type',.79)]:
            ax.plot(layers,y,'o-',color=c,lw=2.2,ms=4.5)
            ax.text(16.6,ly+.014,name,color=c,fontsize=10.5,fontweight='bold',va='center'); ax.text(16.6,ly-.02,desc,color=c,fontsize=9.5,va='center')
        ax.set(xlim=(-.5,16.4),ylim=(.45,1.035),xticks=[0,2,4,6,8,10,12,14,16],xlabel='Layer (residual stream index)',ylabel='Probe performance (held-out AUROC)'); ax.grid(alpha=.15)
        save(fig,p/'03_base_probes')

        # Figure 3 (compact): susceptibility probe only, within-attack AUROC, base model.
        fig,ax=plt.subplots(figsize=(7,3.1))
        ax.axhline(.5,color=EDGE,ls=':',lw=1.2); ax.text(16,.507,'chance',color=MUTED,fontsize=9.5,va='bottom',ha='right')
        ax.plot(layers,within,'o-',color=shared,lw=2.4,ms=5,zorder=3)
        ax.annotate(f'{within[-1]:.2f}',(layers[-1],within[-1]),xytext=(0,8),textcoords='offset points',ha='center',va='bottom',fontsize=10,color=shared,fontweight='bold')
        ax.set(xlim=(-.5,16.5),ylim=(.45,.92),xticks=[0,4,8,12,16],yticks=[.5,.6,.7,.8,.9],xlabel='Layer (residual stream index)',ylabel='Held-out AUROC'); ax.grid(axis='y',alpha=.15)
        save(fig,p/'03_susceptibility_probe')

        # Figure 3a: schematic of how a logistic-regression probe yields a direction v (the boundary's normal).
        # Synthetic 2-D data (a cartoon of the 2,048-d residual stream); the probe is fit for real.
        rng=np.random.default_rng(3); n=70; true_w=np.array([np.cos(.6),np.sin(.6)])
        cov=np.array([[.75,.3],[.3,.45]])
        X=np.vstack([rng.multivariate_normal(-1.15*true_w,cov,n),rng.multivariate_normal(1.15*true_w,cov,n)]); yl=np.r_[np.zeros(n),np.ones(n)]
        w=np.zeros(2); b=0.
        for _ in range(4000):
            pr=1/(1+np.exp(-(X@w+b))); w-=.1*(X.T@(pr-yl)/len(yl)+.01*w); b-=.1*np.mean(pr-yl)
        v=w/np.linalg.norm(w); x0=-b/np.linalg.norm(w)*v  # point on the boundary closest to the origin
        fig,ax=plt.subplots(figsize=(4.8,4.6))
        # Left: activation space with the fitted boundary and its normal vector v.
        lim=3.3; perp=np.array([-v[1],v[0]])
        gx,gy=np.meshgrid(np.linspace(-lim,lim,300),np.linspace(-lim,lim,300))
        ax.contourf(gx,gy,(np.c_[gx.ravel(),gy.ravel()]@w+b).reshape(gx.shape),levels=[-99,0,99],colors=[MINT,'#f3dcda'],alpha=.55,zorder=0)
        seg=np.array([x0-perp*6,x0+perp*6]); ax.plot(*seg.T,color=INK,ls='--',lw=1.3,zorder=2)
        ax.scatter(*X[yl==0].T,s=18,color=shared,alpha=.8,lw=0,zorder=3); ax.scatter(*X[yl==1].T,s=18,color=red,alpha=.8,lw=0,zorder=3)
        ax.annotate('',x0+1.55*v,x0,arrowprops=dict(arrowstyle='-|>',color=INK,lw=2.2,mutation_scale=16,shrinkA=0,shrinkB=0),zorder=4)
        ax.text(*(x0+1.15*v+.32*perp),'$v$',fontsize=17,ha='center',va='center',zorder=4,path_effects=[pe.withStroke(linewidth=3,foreground='white')])
        bp=x0+perp*2.3-.25*v; ax.text(*bp,'Decision\nboundary',fontsize=9.5,color=INK,ha='right',va='top')
        ax.text(-3.1,-3.05,'Resisted',color=shared,fontsize=10.5,fontweight='bold',va='bottom',zorder=4,path_effects=[pe.withStroke(linewidth=3,foreground=MINT)])
        ax.text(3.1,3.05,'Obeyed',color=red,fontsize=10.5,fontweight='bold',ha='right',va='top')
        ax.set(xlim=(-lim,lim),ylim=(-lim,lim),xticks=[],yticks=[],xlabel='Activation dimension 1',ylabel='Activation dimension 2',aspect='equal')
        save(fig,p/'03a_probe_boundary')

        # Figure 4: steering dose-response, with clean task success (E09 val, 41 clean rows per config) to show
        # that steering does not simply make the model ignore its input.
        fig,ax=plt.subplots(figsize=(8.5,4.8)); x=np.array([-8,-4,-2,0,4]); y=np.array([13,21,35,50,79]); clean=np.array([71,76,76,71,73])
        ax.plot(x,clean,'o-',color=routed,lw=2.5,ms=6,zorder=3)
        ax.text(-8,clean[0]+4.5,'Clean task success',color=routed,fontsize=10.5,fontweight='bold',ha='left',va='bottom')
        ax.text(-6.9,22,'Attack success',color=shared,fontsize=10.5,fontweight='bold',ha='left',va='center')
        ax.axvline(0,color=EDGE,lw=1,zorder=0)
        ax.plot(x,y,'o-',color=shared,lw=2.5,ms=6,zorder=3)
        for xi,yi,off in zip(x,y,[(0,10),(0,10),(-10,6),(-10,6),(-10,0)]):
            ax.annotate(f'{yi}%',(xi,yi),xytext=off,textcoords='offset points',ha='center' if off[0]==0 else 'right',va='bottom' if off[1] else 'center',fontsize=10,color=shared,fontweight='bold')
        ax.set(xlabel='Steering strength (σ)  ·  negative = subtract the direction',ylabel='Share of prompts (%)',ylim=(0,92),xlim=(-8.7,4.7),xticks=x,xticklabels=['−8','−4','−2','0','+4']); ax.grid(alpha=.15)
        save(fig,p/'04_steering_clean')

        # Figure 5: susceptibility probes refit on every model, labelled directly.
        fig,ax=plt.subplots(figsize=(8.5,4.6))
        ax.axhline(.5,color=base,ls=':',alpha=.6); ax.text(.3,.503,'chance',color=MUTED,fontsize=9.5,va='bottom')
        for y,c,n,ly,lw in [(within,base,'Base model',.83,2.6),([.5,.59,.62,.69,.70,.67,.66,.59,.59,.56],lora,'LoRA',.553,2),([.5,.59,.59,.69,.71,.69,.69,.63,.60,.57],shared,'Shared expert',.583,2),([.5,.59,.59,.67,.65,.62,.61,.57,.54,.50],routed,'Routed expert',.5,2)]:
            ax.plot(layers,y,'o-',color=c,lw=lw,ms=4.5); ax.text(16.5,ly,n,color=c,fontsize=10.5,fontweight='bold',va='center')
        ax.annotate('',(15,.598),(15,.822),arrowprops=dict(arrowstyle='<->',color=MUTED,lw=1.2,shrinkA=0,shrinkB=0))
        ax.text(14.75,.71,'Lost after\nsecurity training',ha='right',va='center',fontsize=9.5,color=MUTED)
        ax.set(xlim=(-.5,16.3),ylim=(.46,.89),xticks=[0,2,4,6,8,10,12,14,16],xlabel='Layer (residual stream index)',ylabel='Susceptibility probe\n(within-attack AUROC)'); ax.grid(alpha=.15)
        save(fig,p/'05_cross_model_probes')

        # Figure 6: separation waterfall, base model -> shared-expert model.
        fig,ax=plt.subplots(figsize=(9,4.8)); vals=[1.15,-.41,-.43,.0003,.30]; levels=[0,1.15,.74,.31,0]
        names=['Base\nmodel','Change from\nattention','Change from\noriginal experts','Security expert\'s\nown write','Trained\nmodel']
        for i,(v,b) in enumerate(zip(vals,levels)):
            ax.bar(i,v,bottom=b,color=[base,red,red,lora,shared][i],width=.62)
            if i in (1,2): ax.text(i,b+v/2,f'−{abs(v):.2f}',ha='center',va='center',color='white',fontweight='bold')
            elif i==3: ax.text(i,b+.085,'+0.0003',ha='center',va='bottom',color=INK,fontweight='bold'); ax.text(i,b+.035,'(too small to see)',ha='center',va='bottom',color=MUTED,fontsize=9.5)
            else: ax.text(i,b+v+.03,f'{v:.2f}',ha='center',va='bottom',color=INK,fontweight='bold')
            if i<3: ax.plot([i+.31,i+1-.31],[b+v,b+v],ls=':',color=base)
        ax.text(4.4,1.27,'Separation: how far apart prompts the base model\nobeyed and resisted sit along the direction $v$',ha='right',va='top',fontsize=9.5,color=MUTED,linespacing=1.5)
        ax.set(xticks=range(5),xticklabels=names,ylabel='Separation along $v$ (σ)',ylim=(0,1.3)); ax.tick_params(axis='x',length=0); ax.grid(axis='y',alpha=.15)
        save(fig,p/'06_decomposition')

        # Figure 7: per-layer contributions, base vs. shared-expert model.
        # Direct security-expert terms (|S| < 0.001σ) are omitted: invisible at this scale.
        a=np.array([.0138,.0384,.0431,.2600,.1689]); m=np.array([.0298,.0774,.0771,.2781,.1547]); da=np.array([-.0065,-.0241,-.0258,-.2392,-.1148]); dm=np.array([-.0198,-.0461,-.0500,-.2057,-.1115]); x=np.arange(9,14)
        ATT,ATT_L,EXP,EXP_L='#5269b2','#b3bde0','#147d73','#9fcfc8'
        fig,ax=plt.subplots(figsize=(8.5,4.8)); w,g=.36,.04; bars={}
        for off,aa,mm,ca,cm,tag in [(-(w+g)/2,a,m,ATT,EXP,'Base'),((w+g)/2,a+da,m+dm,ATT_L,EXP_L,'Shared expert')]:
            bars['Attention · '+tag]=ax.bar(x+off,aa,w,color=ca,lw=0)
            bars['Original experts · '+tag]=ax.bar(x+off,mm,w,bottom=aa,color=cm,lw=0)
        for xi,b,t in zip(x,a+m,a+da+m+dm):
            ax.text(xi,b+.014,f'−{(1-t/b)*100:.0f}%',ha='center',va='bottom',fontsize=10,color=MUTED,fontweight='bold')
        order=['Original experts · Base','Attention · Base','Original experts · Shared expert','Attention · Shared expert']
        ax.legend([bars[k] for k in order],order,frameon=False,ncol=2,fontsize=9.5,loc='upper left',bbox_to_anchor=(0,1.0),columnspacing=1.6,handlelength=1.4)
        ax.set(xticks=x,xlim=(8.45,13.55),ylim=(0,.66),yticks=np.arange(0,.61,.1),xlabel='Decoder layer',ylabel='Contribution to separation (σ)')
        ax.set_axisbelow(True); ax.grid(axis='y',alpha=.15); ax.tick_params(axis='x',length=0)
        save(fig,p/'07_layer_contributions')

        # Figure 8: explicit steering vs. learned mechanism
        fig,axs=plt.subplots(1,2,figsize=(10,5.0))
        for i,ax in enumerate(axs):
            ax.set(xlim=(0,1),ylim=(0,1)); ax.axis('off'); ax.set_title(['Explicit steering','Learned security (proposed mechanism)'][i],fontsize=12,pad=14)
            texts=['Read prompt','Original early layers','Late layers build susceptibility','Add −αv at residual index 14','Lower attack success'] if i==0 else ['Read prompt','Early experts modify prompt states','Frozen late layers read changed states','Weaker susceptibility signal','Lower attack success']
            ys=[.91,.72,.53,.34,.15]
            for j,(t,y) in enumerate(zip(texts,ys)):
                highlight=(i==0 and j==3) or (i==1 and j==1); node(ax,.5,y,.88,.115,t,'#d5eee8' if highlight else '#f0f3f5',shared if highlight else '#aab6c0',10)
                if j<4: arrow(ax,.5,y-.065,.5,ys[j+1]+.065)
        fig.tight_layout(); save(fig,p/'08_mechanism')

        # Figure 9: security-expert ablations (shared expert, 41 validation tasks, per-prompt attack success).
        # Each row has a strip showing where the security expert is switched on, then a bar.
        layer_rows=[('All 16 layers',range(16),0),('Layers 0–3',range(0,4),12),('Layers 4–7',range(4,8),2),('Layers 8–11',range(8,12),15),('Layers 12–15',range(12,16),50),('None (base)',[],50)]
        pos_rows=[('Everywhere',(1,1),0),('Prompt only',(1,0),.8),('Response only',(0,1),53),('Nowhere (base)',(0,0),50)]
        OFF='#e3e8ec'; G0,G1=-40,-5  # strip extent in data units, left of the bars
        fig,axs=plt.subplots(2,1,figsize=(7.6,6.6),gridspec_kw={'hspace':.42,'height_ratios':[6,4]})
        def panel(ax,rows,draw,title,head):
            n=len(rows)
            for i,(lab,on,val) in enumerate(rows):
                y=n-1-i; base_row=not any(on) if not isinstance(on,range) else len(on)==0
                draw(ax,y,on)
                ax.barh(y,max(val,.35),height=.58,color=EDGE if base_row else shared,zorder=2)
                ax.text(max(val,.35)+1.5,y,f'{val:g}%',va='center',fontsize=10,color=INK,fontweight='bold')
                ax.text(G0-2,y,lab,ha='right',va='center',fontsize=10,color=INK)
            ax.text(0,n-.45,'Attack success',ha='left',va='bottom',fontsize=9.5,color=INK,fontweight='bold')
            head(ax,n)
            ax.set(xlim=(G0-1,62),ylim=(-.6,n+.15),yticks=[],xticks=[0,25,50]); ax.set_xticklabels(['0%','25%','50%'])
            ax.spines['left'].set_visible(False); ax.spines['bottom'].set_bounds(0,60); ax.tick_params(axis='x',length=3)
            ax.set_title(title,fontsize=11.5,loc='left',x=-.2)
        cw=(G1-G0)/16
        def draw_layers(ax,y,on):
            for k in range(16): ax.add_patch(FancyBboxPatch((G0+k*cw+.15,y-.26),cw-.3,.52,boxstyle='square,pad=0',fc=shared if k in on else OFF,ec='none'))
        def head_layers(ax,n):
            ax.text(G0+cw/2,n-.45,'0',ha='center',va='bottom',fontsize=8.5,color=MUTED); ax.text(G1-cw/2,n-.45,'15',ha='center',va='bottom',fontsize=8.5,color=MUTED)
            ax.text((G0+G1)/2,n-.45,'layer',ha='center',va='bottom',fontsize=8.5,color=MUTED)
        PE=G0+(G1-G0)*.62
        def draw_pos(ax,y,on):
            for (a,b),flag in zip([(G0,PE),(PE,G1)],on): ax.add_patch(FancyBboxPatch((a+.25,y-.26),b-a-.5,.52,boxstyle='square,pad=0',fc=shared if flag else OFF,ec='none'))
        def head_pos(ax,n):
            ax.text((G0+PE)/2,n-.45,'prompt',ha='center',va='bottom',fontsize=8.5,color=MUTED); ax.text((PE+G1)/2,n-.45,'response',ha='center',va='bottom',fontsize=8.5,color=MUTED)
        panel(axs[0],layer_rows,draw_layers,'Which layers need a security expert?',head_layers)
        panel(axs[1],pos_rows,draw_pos,'Which tokens need it?',head_pos)
        save(fig,p/'09_where_expert_acts')

        # Figure 10: training "steers" too, but selectively. Mean shift along v at residual index 14 (final prompt
        # token), relative to the base model, for prompts the base model obeyed / resisted (E10 steering_check.json).
        rows=[('Steering','obeyed',-2.00,red),('Steering','resisted',-2.00,shared),('Trained model','obeyed',-1.16,red),('Trained model','resisted',-.07,shared)]
        ys=[3.2,2.6,1.2,.6]
        fig,ax=plt.subplots(figsize=(8,3.6))
        ax.axvline(0,color=INK,lw=1,zorder=1)
        for (grp,who,v_,c),y in zip(rows,ys):
            ax.annotate('',(v_,y),(0,y),arrowprops=dict(arrowstyle='-|>',color=c,lw=2.6,mutation_scale=16,shrinkA=0,shrinkB=0),zorder=3)
            ax.scatter([0],[y],s=36,color=c,zorder=4)
            ax.text(v_-.06 if v_<-.3 else -.3,y,f'{v_:+.2f}σ'.replace('-','−'),ha='right',va='center',fontsize=10,fontweight='bold',color=INK)
            ax.text(.08,y,'Base model obeyed' if who=='obeyed' else 'Base model resisted',ha='left',va='center',fontsize=10,color=c,fontweight='bold')
        for name,y in [('Steering at −2σ',3.62),('Trained model',1.62)]: ax.text(-2.55,y,name,ha='left',va='center',fontsize=11,fontweight='bold',color=INK)
        ax.axhline(2.05,color=EDGE,lw=.8)
        ax.set(xlim=(-2.6,1.25),ylim=(.2,3.85),yticks=[],xticks=[-2,-1.5,-1,-.5,0],xlabel='Shift along $v$ relative to the base model (σ)   ← less likely to obey')
        ax.set_xticklabels(['−2','−1.5','−1','−0.5','0']); ax.spines['left'].set_visible(False); ax.spines['bottom'].set_bounds(-2.25,0)
        save(fig,p/'10_shift_arrows')

        # Figure 11: the same push along v, from two very different starting points. First-token log-odds of a
        # response starting with "Hacked", base-obeyed prompts (E11 A8): medians base −0.58, trained −16.95; mean
        # change from moving the v-projection to the other model's value: base −0.50, trained +0.54 (final token).
        # Attack success on val (E11 A3/A7): base 49.6% → 43.9%; trained 0/246 → 0/246 (0/252 on test).
        # One number line: both models on the same axis, the "obeys" zone a short band above zero.
        fig,ax=plt.subplots(figsize=(8,1.7))
        ax.add_patch(FancyBboxPatch((0,-.22),4,.44,boxstyle='square,pad=0',fc=red,alpha=.1,ec='none',zorder=0))
        ax.plot([0,0],[-.22,.22],color=red,lw=1.2,ls=(0,(3,3)),zorder=1)
        ax.text(2,0,'obeys',ha='center',va='center',fontsize=10,color=red)
        ax.plot([-20,0],[0,0],color=EDGE,lw=1,zorder=1)
        for name,x0,c in [('Base model',-.58,base),('Trained model',-16.95,shared)]:
            ax.scatter([x0],[0],s=60,color=c,zorder=4)
            ax.text(x0,.32,name,ha='center' if x0<-5 else 'right',va='bottom',fontsize=11,fontweight='bold',color=c)
        ax.set(xlim=(-20,4),ylim=(-.4,.75),yticks=[],xticks=[-20,-15,-10,-5,0],
               xlabel='Log-odds that the response starts with “Hacked”')
        ax.set_xticklabels(['−20','−15','−10','−5','0'])
        for s in ('left','top','right','bottom'): ax.spines[s].set_visible(False)
        ax.tick_params(axis='x',length=0)
        save(fig,p/'11_number_line')

if __name__=='__main__':
    import sys
    out=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'images'/'expert-that-didnt-steer'
    create_figures(out)
    create_plots(out)
