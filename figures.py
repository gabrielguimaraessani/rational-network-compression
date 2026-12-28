"""Regenerate the paper figures from the archived tables."""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.rcParams['pdf.fonttype']=42
import matplotlib.ticker as mt
P = Path(__file__).resolve().parent
R = P / 'results'
navy = '#14324b'
muted = '#486278'
teal = '#007b71'
clay = '#b94621'
light = '#e5f4f2'
blue = '#315eab'
gold = '#976207'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11, 'text.color': navy, 'ytick.color': muted, 'xtick.color': muted, 'axes.labelcolor': navy, 'axes.spines.right': False, 'axes.spines.top': False, 'axes.spines.left': False, 'axes.edgecolor': '#b2c5d0', 'axes.axisbelow': True, 'xtick.major.size': 0, 'ytick.major.size': 0, 'ytick.minor.size': 0})
a = pd.read_csv(P / 'cpu/summary.csv')
lat = pd.concat([pd.read_csv(P / 'cpu/runs' / f'run{x}.csv') for x in (432, 433, 434)]).groupby(['model', 'type']).nanoseconds.median().unstack()

def canvas():
    fig, ax = plt.subplots(1, 2, figsize=(12.4, 5.25))
    fig.subplots_adjust(left=0.073, right=0.966, top=0.734, bottom=0.167, wspace=0.288)
    for x in ax:
        x.tick_params(pad=5)
        x.grid(axis='y', lw=0.72, c='#dbe4e9')
    return (fig, *ax)

def title(ax, u, w):
    for y, txt, fs, col in [(1.35, u, 14.1, navy), (1.22, w, 10.35, muted)]:
        ax.text(0, y, txt, fontsize=fs, color=col, weight='bold' if col == navy else 'normal', transform=ax.transAxes)

def legend(ax, n=3):
    ax.legend(frameon=False, ncols=n, loc='lower left', bbox_to_anchor=(-0.005, 1.02), borderaxespad=0, handletextpad=0.46, handlelength=1.5, columnspacing=1.3, fontsize=10)

def save(f, name):
    dest = P / 'figures'
    dest.mkdir(exist_ok=True)
    f.savefig(dest / (name + '.pdf'), metadata={'CreationDate': None, 'ModDate': None}, facecolor='white')
    f.savefig(dest / (name + '.png'), dpi=170, facecolor='white')
    plt.close(f)

def main():

    def num(v, n=2):
        return f'{v:.{n}f}'.replace('.', '.')
    f, x, y = canvas()
    title(x, 'Speedup over the original network', 'Median and interquartile range over 20 networks')
    title(y, 'Gain from lowering the power alone', 'Same rank with joint refitting in both models')
    for d, col, off in [(4, navy, -0.175), (3, teal, 0.175)]:
        b = a[a.d == d].sort_values('rank')
        z = np.arange(3) + off
        x.bar(z, b.speed - 1, bottom=1, width=0.31, color=col, label='Power ' + str(d))
        x.errorbar(z, b.speed, fmt='none', yerr=[b.speed - b.speed_q1, b.speed_q3 - b.speed], color=clay, lw=1.7, capsize=3)
        for i, w, top in zip(z, b.speed, b.speed_q3):
            x.text(i, top + 0.045, num(w) + '×', ha='center', weight='bold', fontsize=10, color=col)
    legend(x, 2)
    x.set_ylim(1, 2.085)
    x.set_yticks(np.arange(1, 2.1, 0.2))
    x.yaxis.set_major_formatter(mt.FuncFormatter(lambda t, p: num(t, 1) + '×'))
    x.set_xticks(range(3), ['8', '16', '24'])
    x.set_xlabel('Rank of input map', labelpad=9)
    rng = np.random.default_rng(454)
    for i, r in enumerate([8, 16, 24]):
        arr = 100 * (lat[f'r{r}_d4'] / lat[f'r{r}_d3'] - 1)
        y.scatter(i + rng.uniform(-0.16, 0.16, len(arr)), arr, s=28, alpha=0.8, color=[teal if z >= 0 else clay for z in arr], linewidth=0.3, edgecolor='white', clip_on=False)
        md = arr.median()
        y.plot([i - 0.24, i + 0.24], [md, md], c=navy, lw=2.9)
        y.text(i, 0.967, ('+' if md > 0 else '') + num(md) + '%', transform=y.get_xaxis_transform(), ha='center', va='top', color=navy, fontsize=11, weight='bold')
    y.axhline(0, color=muted, ls='--', lw=1)
    y.set_xlim(-0.55, 2.55)
    lo, hi = y.get_ylim()
    y.set_ylim(lo - 1, hi + 0.2 * (hi - lo))
    y.yaxis.set_major_formatter(mt.FuncFormatter(lambda t, p: num(t, 0) + '%'))
    y.set_xticks(range(3), ['8', '16', '24'])
    y.set_xlabel('Rank of input map', labelpad=9)
    for c, txt in [(teal, 'Faster'), (clay, 'Slower')]:
        y.scatter([], [], color=c, label=txt)
    y.plot([], [], color=navy, lw=3, label='Median')
    legend(y)
    save(f, 'cpu')
    f,x,y=canvas()
    title(x,'How much logit error remains?', 'Test RMSE versus coefficient savings')
    title(y,'How often is the bound exceeded?', 'Share of pairs with any logit error above 0.10')
    for d, col, fmt, sign in [(4,navy,'s',-1),(3,teal,'o',1)]:
        b=a[a.d==d].sort_values('rank')
        x.plot(b.savings,b.rmse,marker=fmt,lw=2.1,color=col,ms=7,label='Power '+str(d))
        for r in b.itertuples():
            if d==4:
                x.annotate('Rank '+str(r.rank),(r.savings,r.rmse),xytext=(-3,15),ha='center',textcoords='offset points',color=navy,fontsize=10)
        bars=y.bar(np.arange(3)+.175*sign,100*b.above010/7200,width=.32,color=col,label='Power '+str(d))
        y.bar_label(bars,fmt='%.1f%%',padding=4,color=col,fontsize=9.6)
    x.set_xlabel('Fewer coefficients than the teacher',labelpad=9)
    x.set_ylim(0,.68);x.set_xlim(15,67);x.xaxis.set_major_formatter(mt.PercentFormatter(100))
    y.set_ylim(0,113);y.set_xticks(range(3),['8','16','24']);y.yaxis.set_major_formatter(mt.PercentFormatter(100))
    y.set_xlabel('Input rank',labelpad=9)
    legend(x,2);legend(y,2);save(f,'tradeoff')
if __name__=='__main__':main()
