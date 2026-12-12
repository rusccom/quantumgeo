import numpy as np

from .settings import FRACTIONS, FREE_SIZES, INTERACTIONS, PRIMARY, SPIN_SIZES, TIME_STEP, WINDOWS


MODEL = {
    "hamiltonian": "H=J sum_j (Sx_j Sx_j+1 + Sy_j Sy_j+1 + Delta Sz_j Sz_j+1). Periodic spin-1/2 ring, zero field, ground state at zero total Sz.",
    "units": "Spin spacing a=1, exchange J=1, hbar=1. Times use hbar/J and speeds use Ja/hbar.",
    "free": "Half-filled free fermions with antiperiodic momenta for even fermion parity. Block entropies use the occupied projector. A local phase on each site cancels from its eigenvalues. The density response uses occupied and empty propagators.",
    "interacting": "Sparse diagonalization in the zero-magnetization sector. Charge-resolved Schmidt spectra for every contiguous interval. Lanczos evolution of Sz_0|ground> for the real-time response at every separation.",
    "free_sizes": FREE_SIZES, "interacting_sizes": SPIN_SIZES, "interactions": INTERACTIONS,
}

MEASUREMENTS = {
    "entropy": "Natural-log von Neumann S(r) of r consecutive spins. Calabrese-Cardy c=1 gives the candidate d_S(r)/d_S(L/4)=exp(3*(S(r)-S(L/4))) for r>0. The coincident length is assigned zero. Spin ordering and interval cuts are inputs.",
    "operator": "Source and detector at interval cuts both use B_j=(Sz_j+Sz_(j+1))/2. The susceptibility is -i <[B_r(t),B_0]>. Adjacent probes overlap at r=1. The raw point_chi uses Sz instead of B.",
    "arrival": "First linear-interpolated crossing of a fraction of the largest absolute response at that receiver within the chosen window. Thresholds on one common reference use the peak at r=2. A peak below 1e-12 or an unreached threshold gives an undefined time. The coincident distance is set to zero.",
    "window": "Window endpoint w*L/v_Bethe is included by interpolation. The Bethe speed sets the observation horizon only. Shaded bands in the figure span the nine local threshold/window combinations.",
    "time_step": TIME_STEP, "primary_fraction_and_window": PRIMARY, "fractions": FRACTIONS,
    "windows": WINDOWS, "common_r2_fractions": [0.01, 0.025, 0.05],
    "front_velocity": "Reciprocal slope of t(r) versus r with a fitted intercept, max(2,ceil(L/8)) <= r <= floor(3L/8). This velocity depends on the receiver and threshold.",
    "wave_velocity": "At q=2*pi/L Fourier transform the longitudinal point response in space. Its first zero after t=0 gives half-period t0 and v_wave=L/(2*t0). A sine residual quantifies departures from a single frequency in the recorded window.",
    "modular_velocity": "Original project calibration at L=20 and block length 6. Fit the traceless modular Hamiltonian of the ground state to the five open interval bond energies, then fit that profile to the prescribed conformal chord. Compare its velocity with the lowest nonzero momentum response of the same ring.",
    "shape_rms": "Unweighted RMS of differences between profiles normalized at L/4 over disjoint receivers 2 <= r <= L/2. Ideal references are arc r and chord (L/pi)*sin(pi*r/L).",
}

GEOMETRY = {
    "quartets": "For each unordered quartet, maximize the sum of opposite-side squares divided by the sum of the four other squares over all three pairings. A value above 1+1e-9 violates (4.5). Counts include all translations and count each quartet once.",
    "witness_pairing": "For sites a,b,c,d in ascending order, indices 0,1,2 denote the numerator pair ab+cd, ac+bd, ad+bc with squared lengths throughout.",
    "coarse": "Keep quartets whose four successive cyclic gaps are all at least ceil(L/8) sites. Apply the same three-pairing check and numerical tolerance.",
    "gram": "Eigenvalues of the doubly centered squared-distance matrix times -1/2. Translation invariance diagonalizes it by Fourier modes. Positive and negative ranks use 1e-9 times max(1,spectral radius). A negative eigenvalue rules out exact Euclidean embedding.",
    "triangles": "For each unordered triangle compare its largest side to the sum of the other two. Tolerance for counting is a relative 1e-9.",
}

SOURCES = {
    "tensor_prices": "https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/build/intro.tex",
    "four_points": "https://github.com/openai/math/blob/main/preprints/Euclidean-geometry-in-the-asymptotic-spectrum-of-tensors-November-24-2026/build/curvature.tex",
    "entropy_eq_19": "https://arxiv.org/abs/hep-th/0405152",
    "xxz_response": "https://arxiv.org/abs/hep-th/0407108",
}


def shared_bit_prices():
    return dict(geometry="Indices placed at the vertices of a Euclidean square of side 1.",
                binary_pair_edge=1., binary_pair_diagonal=float(np.sqrt(2)),
                three_consecutive_vertices_one_label=float(1 + 1 / np.sqrt(2)),
                three_independent_triangle_wires=float(2 + np.sqrt(2)),
                all_four_one_label=2., all_four_independent_perimeter_wires=4.,
                general="For any finite set of points on this plane the binary diagonal costs half the perimeter of its convex hull, with a segment costing its length. For q labels multiply by log2(q).")


def limits():
    return dict(dimension="The ring and its factorization into spins are supplied. The paper permits Euclidean placements in arbitrary finite dimension. This calculation tests candidate lengths on a specified ring.",
                tensors="Only the stated shared-label tensors and independent wires receive exact placed-tensor prices here. Entropy- or detector-derived distances are candidates for the necessary inequalities.",
                ngc2403="H and lambda*H for lambda>0 have identical ground-state entropies but all response times rescale by 1/lambda. The spin model supplies no coupling from a baryonic mass distribution to a gravitational potential. Neither a0 nor a rotation curve is identifiable from these inputs.",
                continuum="Only the listed finite sizes were computed. The scale cut distinguishes nearby lattice sites from quartets with separations that grow with L.")
