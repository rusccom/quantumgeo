import numpy as np

from xxz_tomography.tomography import chord_length

from .arrival import unfold


def candidate_lengths(entropy, arrival):
    half = len(entropy) - 1
    radii = np.arange(half + 1)
    quarter = half // 2
    lengths = np.exp(3 * (entropy - entropy[quarter]))
    lengths[0] = 0.
    chord = chord_length(radii, 2 * half)
    return dict(arc=radii / quarter, chord=chord / chord[quarter], entropy=lengths,
                arrival=arrival / arrival[quarter])


def shape_rms(candidate, reference):
    return float(np.sqrt(np.mean((candidate[2:] - reference[2:]) ** 2)))


def gram_spectrum(lengths):
    # Double centering D^2 removes the constant Fourier mode on a homogeneous ring.
    spectrum = -0.5 * np.fft.rfft(unfold(lengths) ** 2).real
    spectrum[0] = 0.
    eigenvalues = unfold(spectrum)
    tolerance = 1e-9 * max(1., np.abs(eigenvalues).max())
    positive = eigenvalues[eigenvalues > tolerance]
    negative = eigenvalues[eigenvalues < -tolerance]
    return dict(gram_min=float(eigenvalues.min()), gram_positive=len(positive),
                gram_negative=len(negative), gram_negative_fraction=float(-negative.sum() / positive.sum()))


def triangle_check(distance):
    size = len(distance)
    b, c = np.triu_indices(size - 1, 1)
    sides = np.stack((distance[b + 1], distance[c + 1], distance[c - b]))
    longest = sides.max(axis=0)
    ratio = longest / (sides.sum(axis=0) - longest)
    failed = int(np.count_nonzero(ratio > 1 + 1e-9)) * size
    return dict(triangle_worst=float(ratio.max()), triangle_violations=failed // 3)


def quartet_strip(squared, b, gap):
    size = len(squared)
    first, second = np.triu_indices(size - b - 2 * gap + 1, gap)
    c, d = first + b + gap, second + b + gap
    pairings = np.stack((squared[b] + squared[d - c], squared[c] + squared[d - b],
                         squared[d] + squared[c - b]))
    maximum = pairings.max(axis=0)
    ratio = maximum / (pairings.sum(axis=0) - maximum)
    index = np.argmax(ratio)
    witness = (0, b, int(c[index]), int(d[index]), int(pairings[:, index].argmax()))
    return float(ratio[index]), witness, int(np.count_nonzero(ratio > 1 + 1e-9))


def quartet_check(distance, gap):
    size = len(distance)
    squared = distance ** 2
    strips = [quartet_strip(squared, b, gap) for b in range(gap, size - 3 * gap + 1)]
    worst, witness, _ = max(strips, key=lambda row: row[0])
    # Each translated quartet has four choices of anchored vertex.
    weighted = sum(row[2] for row in strips) * size
    if weighted % 4:
        raise ArithmeticError("Translation counts failed")
    n = size - 4 * gap + 3
    total = size * n * (n - 1) * (n - 2) // 24
    return dict(quartets=total, quartet_violations=weighted // 4, quartet_worst=worst,
                witness_sites=",".join(map(str, witness[:4])), witness_pairing=witness[4])


def geometry_statistics(lengths):
    if not np.all(np.isfinite(lengths)) or np.any(lengths[1:] <= 0):
        raise ArithmeticError("Invalid distances for the geometry analysis")
    distance = unfold(lengths)
    main = gram_spectrum(lengths) | triangle_check(distance) | quartet_check(distance, 1)
    gap = (len(distance) + 7) // 8
    coarse = quartet_check(distance, gap)
    return main | dict(min_gap_coarse=gap, coarse_quartets=coarse["quartets"],
                       coarse_violations=coarse["quartet_violations"], coarse_worst=coarse["quartet_worst"])
