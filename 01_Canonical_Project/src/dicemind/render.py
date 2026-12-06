"""Pure board renderer: returns an RGB array; no state mutation or RNG."""
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Rectangle, FancyArrowPatch
import math

def render_board(board,position=1):
    cols=10; rows=math.ceil(board.n/cols)
    fig=Figure(figsize=(10, max(3.5,rows*.82)),dpi=110,facecolor='#f5f7fa')
    canvas=FigureCanvasAgg(fig); ax=fig.add_subplot(111); ax.set_aspect('equal'); ax.axis('off')
    def xy(s):
        r,c=divmod(s-1,cols); return (cols-1-c if r%2 else c),r
    for s in range(1,board.n+1):
        x,y=xy(s); color='#d6e8df' if s==board.n else '#e5edf5' if (x+y)%2 else '#ffffff'
        ax.add_patch(Rectangle((x,y),1,1,facecolor=color,edgecolor='#a6b4c4',lw=.8))
        ax.text(x+.08,y+.81,str(s),fontsize=9,color='#24374a',va='center')
    for jumps,color,rad in [(board.ladders,'#188252',0),(board.snakes,'#b33c45',.19)]:
        for a,b in jumps.items():
            x,y=xy(a); u,v=xy(b)
            ax.add_patch(FancyArrowPatch((x+.5,y+.5),(u+.5,v+.5),arrowstyle='-|>',mutation_scale=15,connectionstyle=f'arc3,rad={rad}',color=color,lw=2.4,alpha=.82))
    x,y=xy(position); ax.scatter(x+.5,y+.5,s=200,color='#245cc4',edgecolors='white',linewidths=1.5,zorder=8)
    ax.set_xlim(-.1,cols+.1); ax.set_ylim(-.15,rows+.15)
    ax.set_title(f'DiceMind | {board.n} squares | position {position}',loc='left',fontsize=14,fontweight='bold',color='#24374a')
    fig.tight_layout(); canvas.draw(); return np.asarray(canvas.buffer_rgba())[:,:,:3].copy()
