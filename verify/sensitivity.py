"""Sensitivity of the headline (pairs, multiplicative, downward) to grid resolution and onset positions; own code."""
import sys, json
import numpy as np
sys.path.insert(0, 'verify')
import own_pipeline as O

which = sys.argv[1]
if which == 'fine':      # finer grid between 10 and 30 delta, original onsets
    O.RATIOS = [5, 10, 12, 14, 15, 16, 17, 18, 19, 20, 22, 25, 30]
elif which == 'onsets':  # nine onset positions instead of three, original grid
    O.ONSETS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    O.RATIOS = [0.25, 1, 5, 10, 14, 17, 20, 25, 30, 50]
for form in ('mult', 'add'):
    o = O.run('pairs', form)
    o.pop('recs')
    print(which, form, 'ratios', O.RATIOS)
    for d in ('common', 'level', 'zero'):
        print('  ', d, 'rho* %.2f' % o[d]['rho'], 'ci', [round(x, 2) for x in o[d]['ci']], 'P', o[d]['P'])
    sys.stdout.flush()
