import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    n = len(seqs)
    if n == 0:
        return np.empty((0, 0), dtype=int)

    lengths = np.fromiter((len(s) for s in seqs), dtype=np.intp, count=n)
    if max_len is None:
        max_len = int(lengths.max())

    eff = np.minimum(lengths, max_len)
    mask = np.arange(max_len) < eff[:, None]

    # flatten only the kept portions
    if eff.sum() == lengths.sum():          # nothing truncated
        flat = np.concatenate([np.asarray(s) for s in seqs])
    else:
        flat = np.concatenate([np.asarray(s)[:max_len] for s in seqs])

    result = np.full((n, max_len), pad_value, dtype=int)
    result[mask] = flat
    return result