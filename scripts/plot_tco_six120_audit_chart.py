"""Render the sealed audit chart with room between its legend and column titles."""

from unittest.mock import patch

import matplotlib

matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.figure import Figure

from audit_tco_six120_independent import PUBLIC, chart, read


def main():
    adjust, legend = plt.subplots_adjust, Figure.legend
    audit = read(PUBLIC / 'independent_audit_complete.json')
    primary = read(PUBLIC / 'summary.json')

    def space_panels(**options):
        options.update(top=.72)
        adjust(**options)

    def align_legend(figure, *args, **options):
        options.update(loc='upper left', bbox_to_anchor=(.02, .871), borderaxespad=0)
        return legend(figure, *args, **options)

    with patch.object(plt, 'subplots_adjust', space_panels), patch.object(Figure, 'legend', align_legend):
        print(chart(audit['datasets'], primary))


if __name__ == '__main__':
    main()
