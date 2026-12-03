"""Compatibility entrypoint for shared manifest-based research evaluation."""
from training.evaluation import main, compute_ece, wilson_interval

def wilson_ci(k,n,z=1.959963984540054):
    interval=wilson_interval(k,n,z)
    return tuple(round(v*100,2) for v in interval) if interval else (0.,0.)

if __name__=="__main__":main()
