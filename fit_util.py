#!/usr/bin/env python3
## Yi: util to pre-process stress/strain data, tick out bad measurements

import numpy as np

def get_ascend_seq(seq, seq_extra=None):
    id_bad = np.where(seq[1:] <= seq[:-1])[0] # s[i+1] < s[i] 
    id_del = []
    for i in id_bad:
        di = np.where(seq[i:] > seq[i])[0][0]
        id_del.extend(range(i+1,i+di))
    seq = np.delete(seq, id_del)
    if seq_extra is not None:
        seq_extra = np.delete(seq_extra, id_del)
        return seq, seq_extra
    else:
        return seq

def clean_tensile_stress_strain(stress, strain):
    # remove neg strain
    ma_neg_strain = strain < 0 
    strain = strain[~ma_neg_strain]
    stress = stress[~ma_neg_strain]
    # remove stress larger than stress -> maybe merged 
    strain = strain[:np.argmax(stress)+1]
    stress = stress[:np.argmax(stress)+1]
    # get only ascending stress, strain
    strain,stress = get_ascend_seq(strain,stress)
    stress,strain = get_ascend_seq(stress,strain)
    return stress, strain

if __name__ == "__main__":
    fn = 'true_stress_strain_upd.txt'
    stress, strain = np.loadtxt(fn).T
    print(strain.size)
    stress,strain = clean_tensile_stress_strain(stress,strain)
    print(strain.size)