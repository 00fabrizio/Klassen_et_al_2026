"""Shared MC | AM | |Delta| map layout."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import gridspec
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter, MaxNLocator

from toolbox.figures import style
from toolbox.metrics.metric_b import b_dmax

WIDTH = 15.5
PANEL_ASPECT = 1.08
SPECIES_GAP = 0.15
CBAR_RATIO = 0.05
CBAR_SHRINK = 0.86
CMAP = 'inferno'  # default; user decision 2026-12-06 (R1-16): dark background, white labels read well
# Figs. 4 and 5 (energy fluence, integrated fluence) pass cmap='viridis', the original map;
# Fig. 6 (kerma) keeps inferno (user decision 2026-12-07, after Jose's suggestion).
MARGINS = dict(left=0.055, right=0.895, bottom=0.11, top=0.90)


def figure_height(nrows):
    avail_w = WIDTH * (MARGINS['right'] - MARGINS['left'])
    panel_w = avail_w / (2 + SPECIES_GAP) / (3 + CBAR_RATIO)
    return nrows * panel_w * PANEL_ASPECT / (MARGINS['top'] - MARGINS['bottom'])


def mirror(rho, A):
    if np.isclose(rho[0], 0.0):
        return (np.concatenate([-rho[:0:-1], rho]),
                np.concatenate([A[:, 1:][:, ::-1], A], axis=1))
    return (np.concatenate([-rho[::-1], rho]),
            np.concatenate([A[:, ::-1], A], axis=1))


def _ticks_white(ax):
    ax.tick_params(direction='in', which='both', top=True, right=True,
                   colors='white', labelcolor='black')
    for s in ax.spines.values():
        s.set_edgecolor('white')


def diff_label(mc2d, am2d, rho, metric=r'\Delta'):
    """Volume-weighted absolute difference (the paper's Delta, Eq. rel-diff;
    stat 'B' in metric_b.py) and |Delta|max / MC max of one row, over the full
    plotted grid. metric is the mathtext symbol printed for the former."""
    b, dm = b_dmax(mc2d, am2d, rho)
    return b, dm, (rf'${metric} = {b:.1f}$ %' '\n' rf'$\mathrm{{max}} = {dm:.1f}$ %')


def draw(blocks, z, rho, quantity=None, exp_per_row=True, rho_tick_step=2,
         metric=r'\Delta', cmap=CMAP):
    """Draw the map figure; fig.diff_stats lists (header, row, Delta, max) per row.

    metric: mathtext symbol of the volume-weighted absolute difference printed
    in each |Delta| panel, e.g. r'\Delta_{\Phi}' (Fig. 5), r'\Delta_{\mathrm{K}}'
    (Fig. 6), r'\Delta_{\phi}' (Fig. 4).
    """
    style.apply()
    nrows = len(blocks[0]['rows'])
    fig = plt.figure(figsize=(WIDTH, figure_height(nrows)))
    gs_outer = gridspec.GridSpec(1, 2, wspace=SPECIES_GAP)
    cols = [r'$\mathrm{MC}$', r'$\mathrm{AM}$', r'$|\Delta|$']

    first_ax, cbar_ax, cbar_exp = {}, {}, {}
    diff_stats = []
    for si, blk in enumerate(blocks):
        gs = gridspec.GridSpecFromSubplotSpec(
            nrows, 4, subplot_spec=gs_outer[si], wspace=0.0, hspace=0.0,
            width_ratios=[1, 1, 1, CBAR_RATIO])

        block_max = max(float(np.nanmax([mc, am]))
                        for _, mc, am in blk['rows'])
        block_exp = int(np.floor(np.log10(block_max))) if block_max > 0 else 0

        cbar_ax[si] = []
        cbar_exp[si] = []
        for i, (row_label, mc2d, am2d) in enumerate(blk['rows']):
            rho_m, mc = mirror(rho, mc2d)
            _, am = mirror(rho, am2d)
            dif = np.abs(am - mc)
            vmax = float(np.nanmax([mc, am, dif]))
            norm = Normalize(0, vmax if vmax > 0 else 1)
            ext = [rho_m.min(), rho_m.max(), z.min(), z.max()]
            b, dm, dlab = diff_label(mc2d, am2d, rho, metric)
            diff_stats.append((blk['header'], row_label, b, dm))

            for j, dat in enumerate((mc, am, dif)):
                ax = fig.add_subplot(gs[i, j])
                if i == 0 and j == 0:
                    first_ax[si] = ax
                im = ax.imshow(dat, origin='lower', aspect='auto',
                               extent=ext, norm=norm, cmap=cmap)
                _ticks_white(ax)

                half = np.arange(0, np.floor(rho_m.max()) + 1, rho_tick_step)
                xt = np.concatenate([-half[:0:-1], half])
                ax.set_xticks(xt)

                ax.set_xticklabels([f'{abs(int(round(t)))}' for t in xt])
                ax.set_yticks(np.arange(np.ceil(z.min() / 10) * 10,
                                        np.floor(z.max() / 10) * 10 + 1, 10))
                if j == 0 and si == 0:
                    ax.set_ylabel(r'$z$ (cm)')
                else:
                    ax.tick_params(labelleft=False)
                if j == 0:
                    ax.text(0.05, 0.95, row_label, color='white',
                            transform=ax.transAxes, ha='left', va='top',
                            fontsize=style.annot_size())
                if j == 2:
                    ax.text(0.08, 0.95, dlab, color='white',
                            transform=ax.transAxes, ha='left', va='top',
                            fontsize=style.annot_size(), linespacing=1.1)
                if i == nrows - 1:
                    ax.set_xlabel(r'$\rho$ (cm)')
                else:
                    ax.tick_params(labelbottom=False)
                if i == 0:
                    ax.set_title(cols[j])

            cax = fig.add_subplot(gs[i, 3])
            cbar_ax[si].append(cax)
            cb = fig.colorbar(im, cax=cax)
            e = block_exp if not exp_per_row else (
                int(np.floor(np.log10(vmax))) if vmax > 0 else 0)
            cb.locator = MaxNLocator(nbins=8, steps=[1, 2, 2.5, 5, 10])
            cb.update_ticks()
            t = cb.get_ticks()
            lo, hi = norm.vmin, norm.vmax
            cb.set_ticks(t[(t > lo + 0.04 * (hi - lo)) &
                           (t < hi - 0.04 * (hi - lo))])
            cb.ax.yaxis.set_major_formatter(
                FuncFormatter(lambda x, pos, ee=e: f'{x / 10 ** ee:g}'))
            cb.ax.tick_params(colors='white', labelcolor='black',
                              direction='in',
                              labelsize=style.SIZES['tick_labelsize'] - 4)
            for s in cb.ax.spines.values():
                s.set_edgecolor('white')
            cb.ax.yaxis.get_offset_text().set_visible(False)

            cbar_exp[si].append(e if exp_per_row else
                                (block_exp if i == 0 else None))

    fig.subplots_adjust(**MARGINS)

    for si in cbar_ax:
        for cax, e in zip(cbar_ax[si], cbar_exp[si]):
            b = cax.get_position()
            cax.set_position([b.x0, b.y0, b.width, b.height * CBAR_SHRINK])
            if e is not None and e != 0:
                cax.set_title(rf'$\times 10^{{{e}}}$', pad=3, loc='left',
                              fontsize=style.SIZES['tick_labelsize'] - 3)

    fig.canvas.draw()

    for si, blk in enumerate(blocks):
        left = first_ax[si].get_position().x0
        right = cbar_ax[si][0].get_position().x0
        top = first_ax[si].get_position().y1
        fig.text(0.5 * (left + right), top + 0.42 / fig.get_figheight(),
                 blk['header'], ha='center', va='bottom',
                 fontsize=plt.rcParams['axes.titlesize'])

    if quantity is not None:
        p_top = cbar_ax[1][0].get_position()
        p_bot = cbar_ax[1][-1].get_position()

        dx = 0.058 if exp_per_row else 0.034
        fig.text(p_top.x1 + dx, 0.5 * (p_top.y1 + p_bot.y0), quantity,
                 rotation=90, ha='left', va='center',
                 fontsize=plt.rcParams['axes.labelsize'])
    fig.diff_stats = diff_stats
    return fig


def save(fig, name, out_dir):
    return style.save(fig, name, out_dir)
