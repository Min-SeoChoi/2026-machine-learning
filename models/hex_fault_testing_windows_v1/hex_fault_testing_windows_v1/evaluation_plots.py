"""Plain, consistent research figures; fixed scales, no cherry-picked traces."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

KINDS = ['LR', 'RBF_SVM', 'RF']
NAMES = {'LR': 'LR', 'RBF_SVM': 'RBF SVM', 'RF': 'RF'}
COLORS = {'LR': '#35618f', 'RBF_SVM': '#c47b36', 'RF': '#53856b'}
PAIRS = [f'motors_{i}_{j}' for i in range(1, 7) for j in range(i + 1, 7)]
PCOLS = [f'pred_m{i}' for i in range(1, 7)]
YCOLS = [f'y{i}' for i in range(1, 7)]


def style():
    plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 10, 'axes.titlesize': 12, 'axes.labelsize': 10, 'axes.spines.top': False,
        'axes.spines.right': False, 'axes.edgecolor': '#666666', 'axes.linewidth': .7,
        'xtick.color': '#333333', 'ytick.color': '#333333', 'text.color': '#222222',
        'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none'})


def save(fig, folder, name):
    for extension in ['png', 'pdf', 'svg']:
        fig.savefig(folder / f'{name}.{extension}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def pair_label(s):
    return ' + '.join(s.split('_')[1:])


def heat(ax, values, rows, cols, title, decimals=1):
    masked = np.ma.masked_invalid(values)
    cmap = plt.get_cmap('Blues').copy()
    cmap.set_bad('#ededed')
    im = ax.imshow(masked, vmin=0, vmax=100, cmap=cmap, aspect='auto')
    ax.set_xticks(range(len(cols)), cols)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_title(title, pad=12)
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = values[i, j]
            label = f'{v:.{decimals}f}' if np.isfinite(v) else '—'
            ax.text(j, i, label, ha='center', va='center', fontsize=9,
                    color='white' if np.isfinite(v) and v >= 62 else '#222222')
    ax.set_xticks(np.arange(-.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(rows), 1), minor=True)
    ax.grid(which='minor', color='white', linewidth=1)
    ax.tick_params(which='both', length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return im


def pair_heatmaps(pair, folder):
    d = pair[pair.scope == 'double_all720']
    for maneuver, label in [('hover', 'Hover'), ('figure8', 'Figure-eight')]:
        sub = d[d.maneuver == maneuver]
        pivot = sub.pivot(index='condition', columns='model', values='exact_accuracy').reindex(index=PAIRS, columns=KINDS)
        fig, ax = plt.subplots(figsize=(6.3, 8))
        im = heat(ax, pivot.to_numpy() * 100, [pair_label(x) for x in PAIRS],
                  [NAMES[k] for k in KINDS], f'{label}: double-fault identification')
        ax.set_ylabel('Failed motor pair')
        fig.colorbar(im, ax=ax, fraction=.045, pad=.055, label='Exact-set accuracy (%)')
        fig.text(.125, .025, '24 trials per pair · Equal trial weights · 0–2 s after fault', fontsize=9, color='#555555')
        fig.subplots_adjust(bottom=.08)
        save(fig, folder, f'double_pair_heatmap_{maneuver}')
    fig, axes = plt.subplots(1, 2, figsize=(9, 8), sharey=True)
    for ax, maneuver, label in zip(axes, ['hover', 'figure8'], ['Hover', 'Figure-eight']):
        pivot = d[d.maneuver == maneuver].pivot(index='condition', columns='model', values='stable_identification_success_rate').reindex(index=PAIRS, columns=KINDS)
        im = heat(ax, pivot.to_numpy() * 100, [pair_label(x) for x in PAIRS], [NAMES[k] for k in KINDS], label)
    axes[0].set_ylabel('Failed motor pair')
    fig.subplots_adjust(right=.88, bottom=.09, wspace=.17)
    cax = fig.add_axes([.91, .16, .022, .65])
    fig.colorbar(im, cax=cax, label='Sustained identification success (%)')
    fig.suptitle('Correct combination maintained for 0.2 s before the 2 s limit', y=.98, fontsize=12)
    fig.text(.125, .025, '24 trials per pair. Success does not imply correctness at all later times.', fontsize=9)
    save(fig, folder, 'double_pair_stable_success')


def time_plots(prediction, folder, out):
    d = prediction[prediction.condition != 'healthy'].copy()
    d['time_bin'] = np.floor_divide(d.relative_ns, 100_000_000).astype(int)
    table = d.groupby(['model', 'dataset', 'maneuver', 'time_bin']).agg(
        exact_accuracy=('exact_correct', 'mean'), trials=('run_id', 'nunique')).reset_index()
    table['time_s'] = (table.time_bin + .5) * .1
    table.to_csv(out / 'time_accuracy.csv', index=False, encoding='utf-8-sig')
    for dataset, label in [('source', 'Single fault'), ('double', 'Double fault')]:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
        for ax, maneuver, title in zip(axes, ['hover', 'figure8'], ['Hover', 'Figure-eight']):
            for kind in KINDS:
                g = table[(table.dataset == dataset) & (table.maneuver == maneuver) & (table.model == kind)]
                ax.plot(g.time_s, 100 * g.exact_accuracy, label=NAMES[kind], color=COLORS[kind], lw=1.8)
            ax.axvline(0, color='#777777', lw=.8, ls='--')
            ax.set(xlim=(-.5, 2), ylim=(0, 103), xlabel='Time from fault onset (s)', title=title)
            ax.grid(axis='y', color='#dddddd', lw=.5)
        axes[0].set_ylabel('Exact-set accuracy (%)')
        axes[1].legend(frameon=False, loc='lower right')
        fig.suptitle(f'{label}: identification over time', fontsize=13)
        fig.tight_layout(rect=(0, .05, 1, .96))
        fig.text(.08, .015, 'Instantaneous accuracy in 0.1 s bins; not cumulative first-hit success.', fontsize=9)
        save(fig, folder, f'time_accuracy_{dataset}')


def recall_plot(motor, folder):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, maneuver, title in zip(axes, ['hover', 'figure8'], ['Hover', 'Figure-eight']):
        for j, kind in enumerate(KINDS):
            g = motor[(motor.scope == 'double_all720') & (motor.maneuver == maneuver) & (motor.model == kind)].sort_values('motor')
            ax.bar(g.motor + (j - 1) * .24, g.recall * 100, width=.22, label=NAMES[kind], color=COLORS[kind])
        ax.set(xticks=range(1, 7), xlabel='Motor', ylim=(0, 105), title=title)
        ax.grid(axis='y', color='#dddddd', lw=.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel('Fault recall (%)')
    axes[1].legend(frameon=False)
    fig.suptitle('Double-fault test: motor-wise recall', fontsize=13)
    fig.tight_layout()
    save(fig, folder, 'motor_recall_double')


def classify(pred, double):
    motors = [i + 1 for i, x in enumerate(pred) if x]
    if not motors:
        return 'Healthy'
    if double:
        if len(motors) == 1:
            return 'Single'
        if len(motors) >= 3:
            return '3+'
        return ' + '.join(map(str, motors))
    return f'M{motors[0]}' if len(motors) == 1 else 'Multiple'


def confusion_plots(prediction, folder, out):
    exports = []
    for dataset in ['source', 'double']:
        double = dataset == 'double'
        rows = [pair_label(s) for s in PAIRS] if double else ['Healthy'] + [f'M{i}' for i in range(1, 7)]
        cols = ['Healthy', 'Single'] + rows + ['3+'] if double else rows + ['Multiple']
        maneuvers = ['hover', 'figure8'] if double else ['all']
        for maneuver in maneuvers:
            fig, axes = plt.subplots(1, 3, figsize=(16 if double else 12, 6.4 if double else 4.6), sharey=True)
            for ax, kind in zip(axes, KINDS):
                g = prediction[(prediction.dataset == dataset) & (prediction.model == kind) & (prediction.relative_ns >= 0)]
                if maneuver != 'all':
                    g = g[g.maneuver == maneuver]
                true = [pair_label(c) if double else ('Healthy' if c == 'healthy' else 'M' + c.split('_')[1]) for c in g.condition]
                predicted = [classify(p, double) for p in g[PCOLS].to_numpy(int)]
                weights = 1 / g.groupby('run_id').run_id.transform('size').to_numpy()
                matrix = np.zeros((len(rows), len(cols)))
                raw = np.zeros_like(matrix, dtype=int)
                for y, p, w in zip(true, predicted, weights):
                    matrix[rows.index(y), cols.index(p)] += w
                    raw[rows.index(y), cols.index(p)] += 1
                denom = matrix.sum(axis=1, keepdims=True)
                normalized = np.divide(matrix, denom, out=np.zeros_like(matrix), where=denom != 0) * 100
                im = ax.imshow(normalized, vmin=0, vmax=100, cmap='Blues', aspect='auto')
                ax.set_xticks(range(len(cols)), cols, rotation=90 if double else 45, ha='center' if double else 'right', fontsize=8)
                ax.set_yticks(range(len(rows)), rows, fontsize=8)
                ax.set_title(NAMES[kind])
                ax.set_xlabel('Predicted output')
                for i, y in enumerate(rows):
                    for j, p in enumerate(cols):
                        exports.append({'dataset': dataset, 'maneuver': maneuver, 'model': kind,
                                        'true': y, 'predicted': p, 'windows': raw[i, j], 'row_percent': normalized[i, j]})
                        if normalized[i, j] >= 1:
                            ax.text(j, i, f'{normalized[i,j]:.0f}', fontsize=6 if double else 8, ha='center', va='center', color='white' if normalized[i,j] >= 62 else '#222222')
            axes[0].set_ylabel('True condition')
            fig.subplots_adjust(left=.07, right=.92, bottom=.20 if double else .24, top=.85, wspace=.13)
            cax = fig.add_axes([.94, .26, .012, .52])
            fig.colorbar(im, cax=cax, label='Row-normalized (%)')
            title = ('Double fault — ' + ('Hover' if maneuver == 'hover' else 'Figure-eight')) if double else 'Healthy and single-fault holdout'
            fig.suptitle(title, fontsize=13)
            fig.text(.07, .02, 'Non-pair / multiple outputs remain errors; no forced top-two or argmax decoding.', fontsize=9)
            save(fig, folder, f'double_confusion_{maneuver}' if double else 'source_confusion')
    pd.DataFrame(exports).to_csv(out / 'confusion_tables.csv', index=False, encoding='utf-8-sig')


def latency_plot(summary, folder):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, scope, title in zip(axes, ['source_test112', 'double_all720'], ['Single fault', 'Double fault']):
        d = summary[(summary.scope == scope) & (summary.maneuver == 'all')].set_index('model').reindex(KINDS)
        for i, kind in enumerate(KINDS):
            r = d.loc[kind]
            median = r.stable_identification_median_s
            p90 = r.stable_identification_p90_s
            if np.isfinite(median):
                ax.plot([median, p90], [i, i], color=COLORS[kind], lw=2)
                ax.scatter([median], [i], color=COLORS[kind], s=45, zorder=3)
                ax.scatter([p90], [i], color=COLORS[kind], marker='|', s=100)
            ax.text(2.04, i, f'{int(r.stable_identification_successes)}/{int(r.fault_trials)}', va='center', fontsize=9)
        ax.set(xlim=(0, 2.42), xticks=[0, .5, 1, 1.5, 2], yticks=range(3),
               yticklabels=[NAMES[k] for k in KINDS], xlabel='Confirmation delay (s)', title=title)
        ax.set_ylim(2.5, -.65)
        ax.text(2.04, -.47, 'Success', fontsize=9)
        ax.grid(axis='x', color='#dddddd', lw=.5)
    fig.suptitle('Sustained identification: median and 90th percentile', fontsize=13)
    fig.tight_layout(rect=(0, .08, 1, .96))
    fig.text(.08, .02, 'Successful trials only for delay statistics; all faulty trials in success denominator.', fontsize=9)
    save(fig, folder, 'latency_summary')


def make_plots(prediction, trial, summary, pair, motor, out):
    style()
    folder = out / 'figures'
    folder.mkdir(exist_ok=True)
    pair_heatmaps(pair, folder)
    time_plots(prediction, folder, out)
    recall_plot(motor, folder)
    confusion_plots(prediction, folder, out)
    latency_plot(summary, folder)
