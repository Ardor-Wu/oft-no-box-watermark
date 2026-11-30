"""ResNet-ResNet (RR) evaluation summaries (Tables 2, 22, 23 and 24).

Reads the cell-level means in paper_results/rr/cells.csv (33 directed
configuration pairs x 2 victim indices x 2 attacks) and, for the comparison
between the standard CNN and ResNet architectures, paper_results/standard_grid/
cells.csv. Arrows denote surrogate -> victim. A cell is one surrogate
configuration, victim configuration and victim index: the mean of 49
single-surrogate runs for OFT and one k=49 ensemble run for Hu et al.'s attack.
Direction means weight configurations and then the two victim indices equally;
bidirectional means weight the two directions equally.

    python analysis/rr_tables.py           # rewrite the CSV
    python analysis/rr_tables.py --check   # compare with the CSV
"""
import argparse
import csv

from grid import RESULTS
from standard_grid_intervals import check, write

OUTPUT = RESULTS / 'rr' / 'table_values.csv'
RR = 'hidden_rr30db_final46'
# Standard configurations sharing RR's method, secret length and training data.
CNN, RESNET = 'hidden_cnn30db', 'hidden_resnet30db'
FIELDS = ('table', 'comparison', 'victim', 'quantity', 'oft', 'hu')


def read(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def victim_means(cells, pairs, attack, metric):
    """Mean over the (surrogate, victim) pairs for victim index 1 and for victim index 2."""
    column = 'method' if 'method' in cells[0] else 'attack'
    means = []
    for index in ('1', '2'):
        selected = [float(r[metric]) for r in cells
                    if (r['source'], r['victim']) in pairs and r['victim_index'] == index and r[column] == attack]
        assert len(selected) == len(pairs), (pairs, index, attack, len(selected))
        means.append(mean(selected))
    return means


def compute():
    rr = read(RESULTS / 'rr' / 'cells.csv')
    standard = read(RESULTS / 'standard_grid' / 'cells.csv')
    clean = {r['victim_index']: r for r in read(RESULTS / 'rr' / 'clean_victims.csv') if r['victim'] == RR}
    configurations = sorted({r['victim'] for r in rr} - {RR})
    assert len(configurations) == 16
    aligned = [(RR, RR)]
    to_std = [(RR, c) for c in configurations]
    to_rr = [(c, RR) for c in configurations]
    rows = []

    def row(table, comparison, victim, quantity, oft, hu):
        rows.append(dict(table=table, comparison=comparison, victim=victim, quantity=quantity, oft=oft, hu=hu))

    def combined(pairs, cells=rr, metric='ER'):
        """Both victim indices weighted equally: {'oft': value, 'hu': value}."""
        return {a: mean(victim_means(cells, pairs, a, metric)) for a in ('oft', 'hu')}

    def both_directions(first, second):
        return {a: (first[a] + second[a]) / 2 for a in ('oft', 'hu')}

    # Table 2: aligned setting and the bidirectional mean with the 16 standard configurations.
    forward, backward = combined(to_std), combined(to_rr)
    row('2', 'RR -> RR', 'combined', 'ER', **combined(aligned))
    row('2', 'RR <-> Std', 'combined', 'ER', **both_directions(forward, backward))

    # Table 22: the two RR victims without attack, and RR -> RR per victim index.
    for index in ('1', '2'):
        for quantity in ('clean_BA', 'clean_ER', 'unwatermarked_BA', 'unwatermarked_ER'):
            value = float(clean[index][quantity])
            row('22', 'RR victim (no attack)', index, quantity, value, value)
    for metric in ('BA', 'ER'):
        values = {a: victim_means(rr, aligned, a, metric) for a in ('oft', 'hu')}
        for i, index in enumerate(('1', '2')):
            row('22', 'RR -> RR', index, metric, values['oft'][i], values['hu'][i])

    # Table 23: architecture only (HiDDeN, 30 bits and DiffusionDB fixed).
    from_rr, into_rr = combined([(RR, CNN), (RR, RESNET)]), combined([(CNN, RR), (RESNET, RR)])
    row('23', 'RR -> CNN/ResNet', 'combined', 'ER', **from_rr)
    row('23', 'CNN/ResNet -> RR', 'combined', 'ER', **into_rr)
    row('23', 'RR <-> CNN/ResNet', 'combined', 'ER', **both_directions(from_rr, into_rr))
    row('23', 'CNN <-> ResNet', 'combined', 'ER',
        **both_directions(combined([(CNN, RESNET)], standard), combined([(RESNET, CNN)], standard)))

    # Table 24: the two directions with the 16 standard configurations.
    row('24', 'RR -> Std', 'combined', 'ER', **forward)
    row('24', 'Std -> RR', 'combined', 'ER', **backward)
    row('24', 'RR <-> Std', 'combined', 'ER', **both_directions(forward, backward))

    # LPIPS by direction, quoted in the text of the same appendix.
    for comparison, pairs in (('RR -> RR', aligned), ('RR -> Std', to_std), ('Std -> RR', to_rr)):
        row('text', comparison, 'combined', 'LPIPS', **combined(pairs, metric='LPIPS'))
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--check', action='store_true', help='compare with the stored CSV instead of rewriting it')
    args = parser.parse_args()
    result = compute()
    if args.check:
        check(result, OUTPUT, ('oft', 'hu'))
    else:
        write(result, OUTPUT, FIELDS)
