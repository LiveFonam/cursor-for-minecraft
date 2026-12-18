"""Bradley-Terry ratings with bootstrap confidence intervals over a whole round robin matrix.

Input: a JSON file, a list of rows {"a": name, "b": name, "w": wins of a, "l": wins of b, "d": draws}
(several rows per pair are summed), or a JSON object holding such a list under "pairs" or "rows".
Draws (timeouts) count half a win to each side. A weak prior (PRIOR virtual draws of every entrant against a
virtual average player) keeps perfect records finite and lets pairs that cannot run be simply missing: the fit
only uses the pairs that exist, and entrants in a part of the matrix that no played pair links to the rest are
flagged (their rating is then only relative to their own part).
Output: a table sorted by rating (Elo scale, 400/ln 10 per BT unit, mean 1500), 95 per cent bootstrap interval
(resampling rounds inside each pair), points and games, plus the raw win, loss, draw matrix.

  python3 -I bt_ratings.py results.json [--boot 1000] [--prior 1.0] [--seed 1] [--md out.md] [--json out.json]
Pure Python, no numpy, so it runs on Windows and inside WSL alike.
"""
import json, math, random, sys

def load(path):
    rows = json.load(open(path))
    if isinstance(rows, dict):
        rows = rows.get('pairs') or rows.get('rows') or []
    pairs = {}
    for r in rows:
        a, b = r['a'], r['b']
        w, l, d = int(r.get('w', 0)), int(r.get('l', 0)), int(r.get('d', 0))
        if a == b or w + l + d == 0:
            continue
        if (b, a) in pairs:
            a, b, w, l = b, a, l, w
        k = (a, b)
        o = pairs.get(k, [0, 0, 0])
        pairs[k] = [o[0] + w, o[1] + l, o[2] + d]
    return pairs

def fit(names, pairs, prior=1.0, iters=2000, tol=1e-10):
    """MM algorithm with draws as half wins and PRIOR virtual draws against a fixed player of strength 1."""
    idx = {n: i for i, n in enumerate(names)}
    n = len(names)
    p = [1.0] * n
    wins = [prior / 2.0] * n
    games = []  # (i, j, n_ij)
    for (a, b), (w, l, d) in pairs.items():
        i, j = idx[a], idx[b]
        wins[i] += w + d / 2.0
        wins[j] += l + d / 2.0
        games.append((i, j, w + l + d))
    for _ in range(iters):
        denom = [prior / (p[i] + 1.0) for i in range(n)]
        for i, j, m in games:
            s = m / (p[i] + p[j])
            denom[i] += s
            denom[j] += s
        new = [wins[i] / denom[i] if denom[i] > 0 else 1.0 for i in range(n)]
        g = math.exp(sum(math.log(x) for x in new) / n)
        new = [x / g for x in new]
        delta = max(abs(math.log(new[i] / p[i])) for i in range(n))
        p = new
        if delta < tol:
            break
    return [math.log(x) for x in p]

def components(names, pairs):
    parent = {n: n for n in names}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for (a, b) in pairs:
        parent[find(a)] = find(b)
    comp = {}
    for n in names:
        comp.setdefault(find(n), []).append(n)
    return sorted(comp.values(), key=len, reverse=True)

def bootstrap(names, pairs, prior, boot, seed):
    rng = random.Random(seed)
    draws = {n: [] for n in names}
    for _ in range(boot):
        res = {}
        for k, (w, l, d) in pairs.items():
            m = w + l + d
            pw, pl = w / m, l / m
            bw = bl = bd = 0
            for _r in range(m):
                u = rng.random()
                if u < pw: bw += 1
                elif u < pw + pl: bl += 1
                else: bd += 1
            res[k] = [bw, bl, bd]
        th = fit(names, res, prior, iters=400, tol=1e-7)
        for n, t in zip(names, th):
            draws[n].append(t)
    ci = {}
    for n in names:
        v = sorted(draws[n])
        lo = v[int(0.025 * (len(v) - 1))]
        hi = v[int(0.975 * (len(v) - 1))]
        ci[n] = (lo, hi)
    return ci

def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__); return
    path = args[0]
    opt = {'--boot': '1000', '--prior': '1.0', '--seed': '1', '--md': '', '--json': ''}
    for i, a in enumerate(args):
        if a in opt and i + 1 < len(args):
            opt[a] = args[i + 1]
    pairs = load(path)
    names = sorted({x for k in pairs for x in k})
    prior, boot = float(opt['--prior']), int(opt['--boot'])
    th = fit(names, pairs, prior)
    ci = bootstrap(names, pairs, prior, boot, int(opt['--seed'])) if boot > 0 else {n: (t, t) for n, t in zip(names, th)}
    scale = 400.0 / math.log(10)
    pts = {n: 0.0 for n in names}; gms = {n: 0 for n in names}
    for (a, b), (w, l, d) in pairs.items():
        pts[a] += w + d / 2; pts[b] += l + d / 2; gms[a] += w + l + d; gms[b] += w + l + d
    comps = components(names, pairs)
    main_comp = set(comps[0]) if comps else set()
    table = sorted(zip(names, th), key=lambda x: -x[1])
    out = {'ratings': [], 'matrix': [], 'components': comps, 'prior': prior, 'boot': boot}
    lines = ['| rank | entrant | rating | 95% interval | points / games | note |', '|---|---|---|---|---|---|']
    for r, (n, t) in enumerate(table, 1):
        lo, hi = ci[n]
        note = '' if n in main_comp else 'not linked to the main group'
        out['ratings'].append({'name': n, 'rating': 1500 + scale * t, 'lo': 1500 + scale * lo, 'hi': 1500 + scale * hi,
                               'points': pts[n], 'games': gms[n], 'linked': n in main_comp})
        lines.append('| %d | %s | %.0f | %.0f to %.0f | %.1f / %d | %s |' % (r, n, 1500 + scale * t, 1500 + scale * lo,
                                                                           1500 + scale * hi, pts[n], gms[n], note))
    order = [n for n, _ in table]
    lines += ['', 'Raw matrix, row against column, wins-losses-draws (blank = pair not played):', '',
              '| | ' + ' | '.join(order) + ' |', '|---' * (len(order) + 1) + '|']
    for a in order:
        cells = []
        for b in order:
            if a == b: cells.append('x'); continue
            if (a, b) in pairs: w, l, d = pairs[(a, b)]
            elif (b, a) in pairs: l, w, d = pairs[(b, a)]
            else: cells.append(''); continue
            cells.append('%d-%d-%d' % (w, l, d))
            out['matrix'].append({'a': a, 'b': b, 'w': w, 'l': l, 'd': d})
        lines.append('| ' + a + ' | ' + ' | '.join(cells) + ' |')
    md = '\n'.join(lines)
    print(md)
    if opt['--md']: open(opt['--md'], 'w').write(md + '\n')
    if opt['--json']: json.dump(out, open(opt['--json'], 'w'), indent=1)

if __name__ == '__main__':
    main()
