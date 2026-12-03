"""Decision rules independent of model loading and display controls."""
import numpy as np


def assess(components, calibration=None):
    if calibration:
        features = calibration['features']
        if any(components.get(k) is None for k in features):
            raise ValueError('A calibrated decision component is unavailable')
        x = (np.array([components[k] for k in features]) - calibration['mean']) / calibration['scale']
        z = float(x @ np.array(calibration['coef']) + calibration['intercept'])
        score = float(1 / (1 + np.exp(-np.clip(z, -700, 700))))
        threshold = calibration['threshold']
        return score, score >= threshold, threshold, 'fitted'
    sig = components['siglip_probability']
    if sig is None:
        raise ValueError('Legacy classifier unavailable')
    det = max([v for k, v in components.items() if k != 'siglip_probability' and v is not None], default=0.)
    score = float(.6 * sig + .4 * max(sig, det))
    return score, bool(sig >= .55 or (sig >= .4 and det >= .35) or det >= .55), None, 'uncalibrated'

