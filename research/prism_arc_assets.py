"""Load the frozen GELU-1L subject and verified ARC prompt laws."""

import json
from functools import cache
from pathlib import Path

LAWS = ('hex', 'camel', 'indent', 'ifelse', 'caps', 'english', 'spanish', 'icl')


@cache
def native_assets(reference_path, device='cuda'):
    import torch
    from lpe.utils.transformer import Transformer
    from arc_lm.route_paths import law_root
    from arc_lm.experiment import tensor_hash

    torch.set_num_threads(6)
    torch.set_float32_matmul_precision('highest')
    ref = Path(reference_path)
    payload = torch.load(ref/'subject.pt', map_location='cpu', weights_only=True)
    subject = Transformer(payload['config']).eval().requires_grad_(False)
    subject.load_state_dict(payload['weights'])
    metadata = json.loads((ref/'preflight.json').read_text())
    if tensor_hash(subject.state_dict()) != metadata['subject_sha256']:
        raise ValueError('Subject identity mismatch')
    if not json.loads((ref/'input_law_check_corrected.json').read_text())['passed']:
        raise ValueError('Official input-law reproduction checks failed')
    laws = {name:torch.load(law_root(ref, name)/f'law_{name}.pt', map_location=device, weights_only=True)
            for name in LAWS}
    return subject.to(device), laws
