"""Shared style for manuscript figures. Sizes refer to a 480 pt wide figure."""
from pathlib import Path
import argparse
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm
from matplotlib.lines import Line2D

ROOT = Path.cwd()
DATA = ROOT / 'data'
OUT = ROOT / 'figures'
W = 480
INK, AXIS, TICK, RULE = '#121923', '#3B4550', '#26303C', '#697586'
BLUE, RED, TEAL, AMBER = '#2A5B88', '#C5484D', '#278778', '#C57930'
GRID = '#E3E6E9'
DASH = (0, (3.3, 1.95))
REF = (0, (3.0, 2.1))
DOT = (0, (1.45, 1.85))
fonts = {f.name for f in fm.fontManager.ttflist}
family = next(n for n in ('Liberation Sans','Arial','Nimbus Sans','DejaVu Sans') if n in fonts)

STYLE = {
    'font.family': family, 'font.size': 7.05, 'text.color': INK,
    'axes.edgecolor': AXIS, 'axes.linewidth': .60,
    'axes.spines.right':False, 'axes.spines.top':False, 'axes.axisbelow':True,
    'axes.labelcolor':'#10151C', 'axes.labelsize':7.15, 'axes.labelpad':3.05,
    'axes.unicode_minus':True, 'axes.formatter.useoffset':False,
    'axes.grid':True, 'grid.color':GRID, 'grid.linewidth':.445,
    'xtick.color': TICK,'ytick.color':TICK, 'xtick.labelsize':6.55, 'ytick.labelsize':6.55,
    'lines.solid_capstyle':'round', 'lines.dash_capstyle':'butt',
    'lines.solid_joinstyle':'round','lines.linewidth':1.3,
    'legend.frameon':False, 'legend.fontsize':6.25, 'legend.handlelength':2.0,
    'legend.handletextpad':.61, 'legend.borderpad':0, 'legend.labelspacing':.42,
    'legend.borderaxespad':0, 'legend.columnspacing':1.05,
    'pdf.fonttype':42, 'ps.fonttype':42, 'svg.fonttype':'none',
    'svg.hashsalt':'cor-paper-figures', 'path.simplify':False,
    'figure.facecolor':'white', 'axes.facecolor':'white','savefig.facecolor':'white',
    'mathtext.fontset':'custom', 'mathtext.rm':family, 'mathtext.it':family+':italic',
    'mathtext.bf':family+':bold', 'mathtext.sf':family, 'mathtext.cal':'DejaVu Sans',
}

def figure(height):
    return plt.figure(figsize=(W/72, height/72), dpi=180)

def panel(f, x1, x2, letter, title, bottom=29, gap=19, size=7.65):
    height = f.get_figheight()*72
    a = f.add_axes([x1/W,bottom/height,(x2-x1)/W,(height-bottom-gap)/height])
    a.tick_params(which='major',length=2.55,width=.56,pad=2.6,direction='out')
    a.tick_params(which='minor',length=1.45,width=.42,direction='out')
    a.text(0,1,letter,transform=a.transAxes,fontsize=9.4,fontweight='bold',
           va='baseline',ha='left',color=INK).set_transform(
        a.transAxes + mpl.transforms.ScaledTranslation(0,7.35/72,f.dpi_scale_trans))
    a.annotate(title,(0,1),xycoords='axes fraction',xytext=(10.7,7.35),
        textcoords='offset points',va='baseline',ha='left',fontsize=size,
        annotation_clip=False)
    return a

def point(col, mark, size=4.65, hollow=False, alpha=1.0):
    return dict(marker=mark,ms=size,mew=.91 if hollow else .44,
                mec=col if hollow else 'white',mfc='white' if hollow else col,
                color=col,alpha=alpha)

def key(col, mark, size=4.65, hollow=False, style='none', **kwargs):
    return Line2D([],[],**point(col,mark,size,hollow),ls=style,**kwargs)

def legend(a,keys,labels,x,y,loc='upper left',**kwargs):
    return a.legend(keys,labels,loc=loc,bbox_to_anchor=(x,y),**kwargs)

def note(a,x,y,txt,c=RULE,dx=0,dy=0,ha='left',size=6.35,bold=False,**extra):
    return a.annotate(txt,(x,y),xytext=(dx,dy),textcoords='offset points',
                      va='center',ha=ha,fontsize=size,color=c,
                      fontweight='bold' if bold else 'normal',zorder=10,**extra)

def pointer(a,xy,txt,pos,col,ha='center',size=6.35,ls='-',shrink=3):
    a.annotate(txt,xy=xy,xytext=pos,ha=ha,va='center',fontsize=size,color=col,
               arrowprops=dict(arrowstyle='-',color=col,lw=.61,linestyle=ls,
                               shrinkA=1.9,shrinkB=shrink),zorder=8)

def finish(f,name,exports):
    OUT.mkdir(exist_ok=True)
    f.canvas.draw()
    bb = f.get_tightbbox(f.canvas.get_renderer()).transformed(f.dpi_scale_trans)
    if bb.x0<-.25 or bb.y0<-.25 or bb.x1>f.bbox.x1+.25 or bb.y1>f.bbox.y1+.25:
        raise RuntimeError(f'Check the margins in {name} with font {family}: {bb}')
    f.savefig(OUT/(name+'.pdf'),metadata={'Title':name.replace('_',' ').title(),
              'CreationDate':None,'ModDate':None})
    if exports:
        d = ROOT/'exports'
        d.mkdir(exist_ok=True)
        f.savefig(d/(name+'.png'), dpi=600)
        svg = d/(name+'.svg')
        f.savefig(svg,metadata={'Date':None})
        if family=='Liberation Sans':
            src = svg.read_text(encoding='utf-8')
            src = src.replace("font-family: 'Liberation Sans'", "font-family: 'Liberation Sans', Arial, sans-serif")
            svg.write_text(src,encoding='utf-8')
    print('Wrote figures/'+name+'.pdf')
    plt.close(f)

def options():
    p = argparse.ArgumentParser()
    p.add_argument('--exports',action='store_true',help='Also write 600 dpi PNG and editable SVG files.')
    return p.parse_args().exports
