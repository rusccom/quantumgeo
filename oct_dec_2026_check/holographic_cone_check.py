"""Ju & Czech (Nov 16, 2026, arXiv:2611.21726): Non-superbalanced holographic cone."""
import numpy as np

from flatness_test.qwz import corr_kernel
from xxz_tomography.geometry.entropy import entropy_terms

PARTIES = ("A", "B", "C", "D", "E", "F", "G")
LHS_TERMS = ((5, "ACDE"), (4, "BCDF"), (4, "BCEG"), (5, "ACFG"))
RHS_TERMS = ((4, "B"), (2, "ADE"), (3, "ACEF"), (2, "BCDEF"),
             (1, "ACDG"), (2, "AFG"), (2, "BCEFG"))


def eval_inequality(entropy_fn):
    lhs = sum(w * entropy_fn(reg) for w, reg in LHS_TERMS)
    rhs = sum(w * entropy_fn(reg) for w, reg in RHS_TERMS)
    return float(lhs - rhs)


def bell_pair_balance(p1, p2):
    return eval_inequality(lambda reg: float((p1 in reg) ^ (p2 in reg)))


def free_ring_kernel(size):
    momenta = 2 * np.pi * (np.arange(size) + 0.5) / size
    return np.fft.ifft((np.cos(momenta) < 0).astype(float))


def subset_entropy_1d(kernel, indices):
    corr = kernel[(indices[:, None] - indices[None, :]) % len(kernel)]
    vals = np.clip(np.linalg.eigvalsh(corr), 0.0, 1.0)
    return entropy_terms(vals) + entropy_terms(1.0 - vals)


def mmi_triple(entropy_fn):
    return float(entropy_fn("AB") + entropy_fn("BC") + entropy_fn("AC")
                 - entropy_fn("A") - entropy_fn("B") - entropy_fn("C") - entropy_fn("ABC"))


def ring_7party_test(block_len):
    kern = free_ring_kernel(7 * block_len)
    blocks = {p: np.arange(i * block_len, (i + 1) * block_len) for i, p in enumerate(PARTIES)}
    cache = {}

    def s_fn(reg):
        if reg not in cache:
            cache[reg] = subset_entropy_1d(kern, np.concatenate([blocks[c] for c in reg]))
        return cache[reg]

    return {"L": 7 * block_len, "block_m": block_len,
            "ju_czech_eq14_value": eval_inequality(s_fn), "mmi_value": mmi_triple(s_fn)}


def qwz_subset_entropy(kern, coords):
    size = kern.shape[2]
    dx = (coords[:, 0, None] - coords[None, :, 0]) % size
    dy = (coords[:, 1, None] - coords[None, :, 1]) % size
    mat = np.block([[kern[0, 0][dx, dy], kern[0, 1][dx, dy]],
                    [kern[1, 0][dx, dy], kern[1, 1][dx, dy]]])
    vals = np.clip(np.linalg.eigvalsh((mat + mat.conj().T) / 2), 0.0, 1.0)
    return entropy_terms(vals) + entropy_terms(1.0 - vals)


def make_strip_blocks(height):
    blocks = {}
    for i, party in enumerate(PARTIES):
        xs, ys = np.meshgrid(np.arange(2 * i, 2 * i + 2), np.arange(height), indexing="ij")
        blocks[party] = np.column_stack([xs.ravel(), ys.ravel()])
    return blocks


def qwz_2d_strip_test(kern, height):
    blocks, cache = make_strip_blocks(height), {}

    def s_fn(reg):
        if reg not in cache:
            cache[reg] = qwz_subset_entropy(kern, np.vstack([blocks[c] for c in reg]))
        return cache[reg]

    return {"boundary_len": height, "ju_czech_eq14_value": eval_inequality(s_fn),
            "mmi_superbalanced_value": mmi_triple(s_fn)}


def run_holographic_cone_audit():
    kern_2d = corr_kernel(24, 1.0)
    rows_1d = [ring_7party_test(m) for m in (4, 8, 16, 32)]
    rows_2d = [qwz_2d_strip_test(kern_2d, h) for h in (2, 4, 6, 8, 10)]
    slope_2d = float(np.polyfit([r["boundary_len"] for r in rows_2d],
                                [r["ju_czech_eq14_value"] for r in rows_2d], 1)[0])
    return {"paper": "arXiv:2611.21726 (Nov 16, 2026)",
            "bell_pair_AB_divergence_coeff": bell_pair_balance("A", "B"),
            "critical_1d_rings": rows_1d, "area_law_2d_qwz_chern": rows_2d,
            "qwz_2d_linear_area_divergence_slope": slope_2d}
