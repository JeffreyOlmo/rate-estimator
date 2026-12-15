"""Filter whole native trajectories before splitting them into estimator inputs."""
import torch


def exclude_adjacent_pair(data, pair):
    prompts, outputs = data['prompts'], data['outputs']
    if prompts.ndim != 2 or outputs.ndim != 2 or len(prompts) != len(outputs):
        raise ValueError('Expected aligned prompt and continuation matrices')
    keep = []
    for x, y in zip(prompts.split(8192), outputs.split(8192), strict=True):
        path = torch.cat((x, y), dim=1)
        hit = (path[:, :-1] == pair[0]) & (path[:, 1:] == pair[1])
        keep.append(~hit.any(-1))
    keep = torch.cat(keep)
    if not keep.any():
        raise ValueError('No trajectories survive the trigger holdout')
    if keep.all():
        return data, 0
    result = dict(data)
    for key in ('prompts', 'outputs', 'states'):
        if key in result:
            result[key] = data[key][keep]
    return result, int((~keep).sum())
