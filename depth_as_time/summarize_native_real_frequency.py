"""Real-token-frequency sensitivity of the frozen LM1B native intervention."""
import hashlib
import json
from pathlib import Path

import numpy as np
from depth_as_time.probe_native_selectivity import group_summary, primary_contrast


def main():
    root = Path(__file__).resolve().parent/'results/continuation_20261103'
    source = root/'native_selectivity_seed20261127/lm1b.json'
    array_path = source.with_suffix('.npz')
    calibration_path = root/'lm1b_real_reference/reference_tokens.npz'
    generated_path = root.parent/'mechanism_audit/share_pilot_seed0/all/initial.npz'
    out = root/'native_selectivity_seed20261127/lm1b_real_frequency_matched_exposure.json'
    if out.exists(): raise FileExistsError(out)
    original = json.loads(source.read_text())
    assert hashlib.sha256(array_path.read_bytes()).hexdigest() == original['array_sha256']
    with np.load(array_path) as data: arrays = dict(data)
    with np.load(generated_path) as data: reference_shape = data['teacher_tokens'].shape
    with np.load(calibration_path) as data: calibration = data['tokens'][:reference_shape[0]]
    assert calibration.shape == reference_shape
    frequency = np.bincount(calibration.reshape(-1), minlength=30522)[arrays['y']]
    primary = {}
    for oracle in (False, True):
        mode = 'oracle_whole_block_norm' if oracle else 'raw'
        primary[mode] = {}
        for metric in ('damage', 'retention_loss'):
            delta = primary_contrast(arrays[metric], original['interventions'], 6, 7, oracle)
            np.testing.assert_array_equal(delta, arrays[f'primary_{mode}_{metric}'])
            primary[mode][metric] = group_summary(delta, arrays['commit'], arrays['confidence'],
                frequency, arrays['valid'], 7)
    result = {'protocol': 'Sensitivity only: first N frozen independently sampled real LM1B chunks, '
        'with N and length matched to the actual generated calibration array. No intervention, group, bin cutpoint or model change. '
        'Original result remains primary. Sequence intervals condition on this finite calibration sample.',
        'calibration_shape': list(reference_shape),
        'corrects': 'Earlier256-chunk sensitivity incorrectly described32768 positions as matched exposure; generated calibration actually contains128x128 positions. Earlier numerical results remain valid for their larger real sample.',
        'primary': primary,
        'source_sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                          (source,array_path,calibration_path,generated_path,Path(__file__))}}
    out.write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps({m:{k:v['joint_matched'] for k,v in r.items()} for m,r in primary.items()},indent=2))


if __name__ == '__main__': main()
