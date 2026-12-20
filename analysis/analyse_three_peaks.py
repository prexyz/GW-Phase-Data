#!/usr/bin/env python3
"""Direct morphology classification of the dense GW N=60 histograms.

Usage: python3 analyse_three_peaks.py RUN_DIR [--output DEST]
RUN_DIR can be the run folder, aggregate folder, dist_eigen file, aggregate.zip,
or the resulting pooled_histograms.npz.
Requires NumPy and SciPy. The source run is never modified.
"""
import argparse
import csv
import hashlib
import io
import json
import shutil
import zipfile
from pathlib import Path

import numpy as np
import scipy
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

N = 60
BINS = 512
X = np.linspace(-2 + 1/256, 2 - 1/256, BINS)
SIGMAS = (2, 3, 5, 8)
PROM = 0.012


def characterize(y, sigma=3, prom=PROM):
    # The previous raw-histogram morphology detector, applied to the
    # unrestricted pooled histogram (column 8 of dist_eigen).
    z = gaussian_filter1d((y + y[::-1]) * .5, sigma)
    h, xx = z[BINS//2:], X[BINS//2:]
    ref = float(h.max())
    if ref <= 0:
        raise ValueError("Empty histogram")
    inds, _ = find_peaks(h, prominence=prom*ref, distance=5)
    central = h[0] > np.mean(h[6:13]) and h[0] > h[5]
    valid = []
    for i in inds:
        if not .10 <= xx[i] <= 1.5:
            continue
        valley = np.argmin(h[:i+1])
        depth = (min(h[0], h[i]) - h[valley])/ref
        if depth > prom and .025 < xx[valley] < xx[i]-.025:
            valid.append((i, float(depth), float(xx[valley])))
    return dict(detected=int(central and bool(valid)), central=int(central),
                depth=max((v[1] for v in valid), default=0.0),
                outer_peak_z=float(xx[valid[0][0]]) if valid else None,
                valley_z=valid[0][2] if valid else None,
                resolved_side_peaks=len(valid))


def read_source(source):
    if source.suffix == '.npz':
        with np.load(source,allow_pickle=False) as d:
            nr=len(d['gr'])
            c=np.column_stack([d['gr'],d['g2'],d['g4']])
            arr=np.zeros((nr,BINS,10))
            arr[:,:,:3]=c[:,None,:]
            arr[:,:,3]=d['z']
            arr[:,:,7]=d['rho']
        cfg_path=source.parent/'aggregate_config.txt'
        cfg=cfg_path.read_text() if cfg_path.is_file() else ''
        if 'N=' in cfg and dict(l.split('=',1) for l in cfg.splitlines() if '=' in l).get('N') != str(N):
            raise ValueError('Unexpected N in config')
        return arr.reshape(-1,10), cfg, str(source), hashlib.sha256(source.read_bytes()).hexdigest(), 'npz'
    if source.is_file() and zipfile.is_zipfile(source):
        with zipfile.ZipFile(source) as zf:
            matches = [p for p in zf.namelist() if p.rsplit('/',1)[-1]=='dist_eigen']
            if len(matches) != 1:
                raise ValueError("Expected exactly one dist_eigen in archive")
            name = matches[0]
            prefix = name[:-len('dist_eigen')]
            data = zf.read(name)
            cfg = zf.read(prefix+'aggregate_config.txt').decode() if prefix+'aggregate_config.txt' in zf.namelist() else ''
    else:
        if source.is_dir():
            choices = [p for p in (source/'aggregate'/'dist_eigen', source/'dist_eigen') if p.is_file()]
            if len(choices) != 1:
                raise ValueError("Supply the exact dist_eigen file or its aggregate folder")
            source = choices[0]
        data = source.read_bytes()
        c = source.parent/'aggregate_config.txt'
        cfg = c.read_text() if c.is_file() else ''
        name = str(source)
    meta = dict(l.strip().split('=',1) for l in cfg.splitlines() if '=' in l)
    if 'N' in meta and int(meta['N']) != N:
        raise ValueError(f"Expected N={N}; got {meta['N']}")
    if 'bins' in meta and int(meta['bins']) != BINS:
        raise ValueError(f"Expected {BINS} bins; got {meta['bins']}")
    arr = np.loadtxt(io.BytesIO(data))
    if arr.ndim != 2 or arr.shape[1] != 10:
        raise ValueError("Expected the ten-column dist_eigen format")
    if not np.isfinite(arr).all():
        raise ValueError("Nonfinite data in histogram file")
    return arr, cfg, name, hashlib.sha256(data).hexdigest(), 'dist_eigen'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('--output', type=Path, default=Path('GW_N60_3peaks_analysis'))
    parser.add_argument('--reference', type=Path,
                        default=Path(__file__).with_name('morphology_N60_three_peak_digitized.csv'))
    args = parser.parse_args()
    a, cfg, name, sha, source_kind = read_source(args.source)
    # Sort by g4, g2, gr and histogram coordinate; verify complete unique blocks.
    a = a[np.lexsort((a[:,3],a[:,0],a[:,1],a[:,2]))]
    if len(a) % BINS:
        raise ValueError("Incomplete histogram: row count not divisible by 512")
    a = a.reshape(-1,BINS,10)
    if not np.all(a[:,:,:3] == a[:,:1,:3]):
        raise ValueError("Missing or extra bins in at least one coupling block")
    couplings = a[:,0,:3]
    if len(np.unique(couplings,axis=0)) != len(a):
        raise ValueError("Duplicate parameter points")
    if not np.allclose(a[:,:,3],X[None,:],atol=6e-6,rtol=0):
        raise ValueError("Missing/duplicate bins or unexpected eigenvalue coordinate grid")
    h = a[:,:,7]
    if np.any(h<0):
        raise ValueError("Negative density")
    mass = h.sum(axis=1)/128
    if not np.allclose(mass,1,rtol=0,atol=1e-4):
        raise ValueError("Pooled histogram not normalized; verify data format")
    gr,g2,g4 = couplings.T
    if np.any(gr <= 0):
        raise ValueError("Dimensionless morphology coordinates require positive gr")
    # Round only dimensionless coordinates, to match the decimal scan grid.
    q = np.round(g4/gr**2,10); m = np.round(g2/gr,10)
    ref = {}
    if args.reference.is_file():
        with args.reference.open() as f:
            for r in csv.DictReader(f):
                key = (round(float(r['g4_over_gr2']),10),round(float(r['g2_over_gr']),10))
                if key in ref:
                    raise ValueError("Duplicate reference coordinate")
                ref[key] = int(r['three_peak_detected'])
    elif args.reference != Path(__file__).with_name('morphology_N60_three_peak_digitized.csv'):
        raise FileNotFoundError(args.reference)
    rows = []
    for i, density in enumerate(h):
        values = {s:characterize(density,s) for s in SIGMAS}
        v = values[3]
        row = dict(g4_over_gr2=q[i],g2_over_gr=m[i],three_peak_detected=v['detected'],
                   gr=gr[i],g2=g2[i],g4=g4[i],**{k:z for k,z in v.items() if k!='detected'},
                   histogram_mass=mass[i],
                   raw_asymmetry_L1=float(np.abs(density-density[::-1]).sum()/128),
                   **{f'detected_sigma{s}':values[s]['detected'] for s in SIGMAS},
                   digitized_flag=ref.get((q[i],m[i])))
        row['agrees_with_digitized'] = None if row['digitized_flag'] is None else int(row['digitized_flag']==v['detected'])
        rows.append(row)
    out=args.output
    out.mkdir(parents=True,exist_ok=True)
    def write_csv(filename,fields):
        with (out/filename).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
            w.writeheader();w.writerows(rows)
    write_csv('morphology_N60_three_peak_direct.csv',['g4_over_gr2','g2_over_gr','three_peak_detected'])
    write_csv('peak_diagnostics.csv',list(rows[0]))
    # Retain the unmodified, unsymmetrized, unrestricted pooled histograms;
    # no rounding or further reduction of the printed density values.
    npz_target=out/'pooled_histograms.npz'
    if npz_target.resolve()!=args.source.resolve():
        np.savez_compressed(npz_target,gr=gr,g2=g2,g4=g4,
                            g4_over_gr2=q,g2_over_gr=m,z=X,rho=h)
    matches=[r for r in rows if r['digitized_flag'] is not None]
    summary=dict(source=name,source_kind=source_kind,source_sha256=sha,N=N,N_verified_in_config='N=' in cfg,
                 points=len(rows),bins=BINS,pool_column_1based=8,primary_sigma_bins=3,
                 relative_prominence_and_valley_depth=PROM,
                 unique_g4_over_gr2=sorted(set(q)),unique_g2_over_gr=sorted(set(m)),
                 detected_by_sigma={str(s):sum(r[f'detected_sigma{s}'] for r in rows) for s in SIGMAS},
                 matched_digitized_points=len(matches),
                 digitized_three_peak_points=sum(r['digitized_flag'] for r in matches),
                 discrepancies=sum(not r['agrees_with_digitized'] for r in matches),
                 min_histogram_mass=float(mass.min()),max_histogram_mass=float(mass.max()),
                 numpy=np.__version__,scipy=scipy.__version__)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if cfg: (out/'aggregate_config.txt').write_text(cfg)
    else: print('WARNING: N=60 not independently confirmed; no aggregate_config.txt')
    target_script = out/'analyse_three_peaks.py'
    if target_script.resolve()!=Path(__file__).resolve():
        shutil.copyfile(__file__,target_script)
    if ref:
        target_ref=out/'morphology_N60_three_peak_digitized.csv'
        if target_ref.resolve()!=args.reference.resolve():
            shutil.copyfile(args.reference,target_ref)
    print(json.dumps(summary,indent=2))

if __name__=='__main__':
    main()
