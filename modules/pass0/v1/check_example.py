"""Verify both packaged estimators against the saved courtyard experiment."""
from pathlib import Path
import sys,json
sys.dont_write_bytecode=True
import numpy as np
import g_motion as m
from g_with_ecc import estimate_forward as with_ecc
from g_without_ecc import estimate_forward as without_ecc

def main():
    root=Path(__file__).resolve().parent
    images=[m.gray(np.load(root/'examples'/f'mip4_frame{i}.npy',allow_pickle=False)) for i in (0,1)]
    expected=json.loads((root/'examples/expected.json').read_text('utf-8'));result={}
    for name,fn in [('with_ecc',with_ecc),('without_ecc',without_ecc)]:
        out=fn(*images);err=float(np.max(np.abs(np.asarray(out['G'])-expected[name]['G'])))
        assert err<1e-6,(name,err)
        assert bool(out['valid'])==expected[name]['valid']
        assert len(out['refinement'])==expected[name]['attempts']
        result[name]={'max_matrix_difference':err,'valid':bool(out['valid']),'ecc_attempts':len(out['refinement'])}
    print(json.dumps({'status':'passed','example':'courtyard 84x47 mip4 RGB','results':result},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
