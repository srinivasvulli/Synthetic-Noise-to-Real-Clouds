"""Per-site tests in the paper that the evaluation notebook does not write in the form the paper uses:
  1. tests quoted in the text of Sections 3.1 and 4.1
  2. Holm correction for family 3, labelled real clouds (22 tests, four main arms); the notebook's CSV files
     correct over more tests, because they also include MC dropout and further metrics
  3. Holm correction for family 4, cloud-cover trends (22 tests)
Needs numpy and scipy. Unzip the files in results/ first, then run:  python tools/paper_tests.py results"""
import csv, glob, json, os, sys
import numpy as np
from scipy import stats

ROOT = sys.argv[1] if len(sys.argv) > 1 else 'results'
ARMS = {'baseline': 'softmax baseline', 'aleatoric': 'heteroscedastic single model', 'epistemic': 'softmax ensemble',
        'combined': 'heteroscedastic ensemble', 'mcdropout': 'MC dropout'}


def load(folder, arm, suffix):
    files = [glob.glob(f'{ROOT}/**/{folder}/{arm}_r{r}{suffix}.json', recursive=True) for r in range(5)]
    assert all(files), f'{folder}/{arm}: files not found under {os.path.abspath(ROOT)}. Unzip them first.'
    return [json.load(open(f[0]))['sites'] for f in files]


def site_mean(folder, arm, suffix, metric):
    """Mean over the five repeats for every site; a site needs all five."""
    values = {}
    for sites in load(folder, arm, suffix):
        for s in sites:
            if s.get(metric) is not None:
                values.setdefault(s['site'], []).append(s[metric])
    return {k: float(np.mean(v)) for k, v in values.items() if len(v) == 5}


def difference(A, B, keep=None):
    return np.array([A[s] - B[s] for s in sorted(set(A) & set(B)) if keep is None or s in keep])


def holm(p):
    p = np.asarray(p)
    out, running = np.empty(len(p)), 0
    for i, k in enumerate(np.argsort(p)):
        running = max(running, (len(p) - i) * p[k])
        out[k] = min(running, 1)
    return out


print('1. Tests quoted in the text (clean data, 22 sites)')
for a, b, m in (('epistemic', 'baseline', 'trans_recall'), ('combined', 'epistemic', 'trans_precision'),
                ('combined', 'epistemic', 'trans_f1'), ('mcdropout', 'baseline', 'false_transition_rate')):
    d = difference(*(site_mean('results_extra', x, '_clean_extra', m) for x in (a, b)))
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    print(f'   {ARMS[a]} minus {ARMS[b]}, {m}: {d.mean():+.2g} [{d.mean() - half:+.2g}, {d.mean() + half:+.2g}], '
          f't-test p = {stats.ttest_1samp(d, 0).pvalue:.3f}, Wilcoxon p = {stats.wilcoxon(d).pvalue:.3f}, '
          f'lower at {(d < 0).sum()} of {len(d)} sites')

print('2. Family 3: labelled real clouds, sites with at least 500 cloudy pixels')
C = lambda arm, m: site_mean('results_calib_v2', arm, '_clean_calib', m)
keep = {s for s, n in C('baseline', 'cloud_n').items() if n >= 500}
rows = [(f'{ARMS[a]}, cloudy minus clear, {m}', difference(C(a, 'cloud_' + k), C(a, 'clear_' + k), keep))
        for a in list(ARMS)[:4] for m, k in (('accuracy', 'oa'), ('confidence', 'conf'), ('total uncertainty', 'total'),
                                             ('false-transition rate', 'ftr'))]
rows += [(f'softmax ensemble minus baseline on cloudy pixels, {m}', difference(C('epistemic', 'cloud_' + k), C('baseline', 'cloud_' + k), keep))
         for m, k in (('false-transition rate', 'ftr'), ('NLL', 'nll'), ('Brier score', 'brier'), ('accuracy', 'oa'),
                      ('transition recall', 'trans_recall'), ('transition precision', 'trans_precision'))]
p = [stats.ttest_1samp(d, 0).pvalue for _, d in rows]
for (name, d), raw, adj in zip(rows, p, holm(p)):
    print(f'   {name}: {d.mean():+.3f}, {len(d)} sites, p = {raw:.4f}, Holm p = {adj:.4f}')

print('3. Family 4: cloud-cover trends (from the four-decimal p values in figures/table_den_cloud_dose_trend.csv)')
table = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'figures', 'table_den_cloud_dose_trend.csv')
rows = list(csv.DictReader(open(table)))
for r, adj in zip(rows, holm([float(r['p_wilcoxon']) for r in rows])):
    print(f"   {ARMS[r['arm']]}, {r['metric']}: p = {r['p_wilcoxon']}, Holm p = {adj:.3f}")
