import numpy as np

def pad_sequences(seqs: list, pad_value: int = 0, max_len: int | None = None) -> np.ndarray:
    if len(seqs) == 0:
        return np.empty((0, 0), dtype=int)

    if max_len is None:
        max_len = max(len(seq) for seq in seqs)

    padded_seqs = []

    for seq in seqs:
        seq = np.asarray(seq, dtype=int)[:max_len]

        padded_seq = np.pad(
            seq,
            (0, max_len - len(seq)),
            constant_values=pad_value
        )

        padded_seqs.append(padded_seq)

    return np.asarray(padded_seqs, dtype=int)