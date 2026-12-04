import numpy as np

def rmsprop_step(
    w: list,
    g: list,
    s: list,
    lr: float = 0.001,
    beta: float = 0.9,
    eps: float = 1e-8,
) -> tuple[list, list]:

    w = np.asarray(w)
    g = np.asarray(g)
    s = np.asarray(s)
    s_new = beta * s + (1-beta)*g*g
    w = w -  lr * g / (np.sqrt(s_new+eps))
    return (w,s_new)