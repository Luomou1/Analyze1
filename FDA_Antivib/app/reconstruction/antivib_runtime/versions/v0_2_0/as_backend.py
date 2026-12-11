"""每像素按预测计数方差加权SVD，物理频带与整图High2G保持原规则。"""
import numpy as np

from app.reconstruction.gfda_1_config import Gfda1Config
from app.reconstruction.gfda_1_spectrum import reconstruct_windowed,fit_centered
from app.reconstruction.gfda_inverse import MAX_CONDITION
from app.reconstruction.spectrum import SpectrumResult


def weighted_operator(positions,bins,step,weights):
    n = len(positions)
    omega = 2*np.pi*bins/(n*step)
    angles = (positions-positions[0])[:,None]*omega
    design = np.column_stack((np.ones(n),np.cos(angles),np.sin(angles)))
    root = np.sqrt(weights/np.median(weights))
    u,s,vh = np.linalg.svd(design*root[:,None],full_matrices=False)
    if design.shape[1]>n or s[-1]<=s[0]/MAX_CONDITION:
        raise ValueError('加权频谱观测秩亏或病态')
    inverse = ((vh.T/s)@u.T)*root[None,:]
    count = len(bins)
    operator = n/2*(inverse[1:count+1].T+1j*inverse[count+1:].T)
    return operator*np.exp(1j*positions[0]*omega)


def frontend(cube,positions,step,law,prediction_raw,*,sensor_cube):
    config = Gfda1Config()
    baseline,details = reconstruct_windowed(cube,positions,step,4095.,3,config,sensor_cube=sensor_cube)
    if law.slope==0:
        return baseline
    shape,total = cube.shape[:2],cube.shape[-1]
    length = baseline.frame_count
    flat,sensor = cube.reshape(-1,total),sensor_cube.reshape(-1,total)
    prediction = prediction_raw.reshape(-1,total)
    starts,peaks = details['gfda_1_window_start_map'].ravel(),details['gfda_1_peak_frame_map'].ravel()
    bins = details['gfda_inverse_bins']
    b,a,carrier,power,reference = (np.full(len(flat),np.nan) for _ in range(5))
    valid = np.zeros(len(flat),dtype=bool)
    left,right = np.zeros(len(flat),dtype=int),np.zeros(len(flat),dtype=int)
    for start in np.unique(starts[starts>=0]):
        rows = np.flatnonzero(starts==start)
        coords = positions[start:start+length]
        spectra = np.empty((len(rows),len(bins)),dtype=complex)
        refs = positions[np.clip(peaks[rows],start,start+length-1)]
        for j,p in enumerate(rows):
            weights = 1/law.variance(prediction[p,start:start+length])
            operator = weighted_operator(coords-coords[0],bins,step,weights)
            signal = flat[p,start:start+length]
            spectra[j] = ((signal-np.median(signal))@operator)*np.exp(
                -2j*np.pi*bins*(refs[j]-coords[0])/(length*step))
        fit = fit_centered(spectra,bins,length,4095.,3,config.fit_mode)
        ok = fit.valid&~np.any(sensor[rows,start:start+length]>=4095.,axis=1)
        b[rows],a[rows],carrier[rows] = fit.slope,fit.intercept,fit.peak
        power[rows],reference[rows] = fit.power.max(axis=1),refs
        valid[rows],left[rows],right[rows] = ok,fit.left,fit.right
    b[~valid],a[~valid],carrier[~valid] = np.nan,np.nan,np.nan
    coarse = reference+b*length*step/(2*np.pi)
    phase = a+b*carrier
    arrays = [v.reshape(shape) for v in (coarse,phase,b,a,carrier,power,valid,left,right,reference)]
    return SpectrumResult(*arrays,length,step)
