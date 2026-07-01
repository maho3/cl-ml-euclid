"""Scatter of photometric richness vs M200c for dC100:
true masses (blue x) and MAMPOSSt predictions (red 68% error bars).

Uses the processed data (true mass + richness) and the MAMPOSSt samples,
joined on the AMICO cluster ID.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROC = 'path/tp/APR24dC100'
MAM = 'path/to/mamposst_newprior_dec1824/result_MockFS_NewAMICO_deep100.dat'


# AMICO/MAMPOSSt r200 [Mpc/h] -> log10(M200c), see preprocessing
def r2logm(r):
    return (np.log10(r) + 5.30640) / 0.36752


# --- processed data: true log-mass + photometric richness, keyed by cluster ID
proc = pd.DataFrame({
    'id': np.load(f'{PROC}/ids_batch.npy'),
    # log10 M200c (true)
    'mtrue': np.load(f'{PROC}/theta_batch.npy')[:, 0],
    # lambda_phot (AMICO)
    'lam': np.load(f'{PROC}/metas_batch.npy')[:, 1],
})

# --- MAMPOSSt predictions: r200 -> log-mass (best + 68% bounds)
m = pd.read_csv(MAM, delimiter=' ', skipinitialspace=True)
m['id'] = m['#ClusterID'].astype(int)
for c in ['r200MAM', 'r200low(68)', 'r200up(68)']:
    m['logm' + c[4:]] = r2logm(m[c])
mam = m[['id', 'logmMAM', 'logmlow(68)', 'logmup(68)']]

df = proc.merge(mam, on='id', how='inner')           # clusters with both
# drop the handful of failed fits with inverted/non-finite error bars
ok = (df['logmlow(68)'] <= df['logmMAM']) & (df['logmMAM'] <= df['logmup(68)'])
df = df[ok & np.isfinite(df['logmMAM'])]

# --- plot
fig, ax = plt.subplots(figsize=(11, 4.5))
ax.set_xscale('log')
ax.plot(df['lam'], df['mtrue'], 'x', color='C0', ms=4, alpha=0.5,
        label='true mass')
ax.errorbar(df['lam'], df['logmMAM'],
            yerr=[df['logmMAM'] - df['logmlow(68)'],
                  df['logmup(68)'] - df['logmMAM']],
            fmt='.', color='C3', ms=3, alpha=0.5, elinewidth=0.6,
            label='MAMPOSSt (68%)')
ax.set(xlabel=r'Photometric richness $\lambda_{\rm phot}$',
       ylabel=r'$\log_{10}\,[M_{200c}\,/\,(h^{-1}M_\odot)]$',
       xlim=(3, 200), ylim=(12.5, 15.3))
ax.legend(loc='lower right')
plt.tight_layout()
plt.savefig('mamposst_lambda_mass.png', dpi=130)
print(f'plotted {len(df)} clusters -> mamposst_lambda_mass.png')
