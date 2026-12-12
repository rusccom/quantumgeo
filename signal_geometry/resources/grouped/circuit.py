"""Nearest-neighbor CNOT layers for reading disjoint group parities after local basis rotations."""


def _compress(layers, start, length):
    output = start + length // 2
    last = start + length - 1
    for site in range(start, output - 1):
        layers[site - start].append((site, site + 1))
    for site in range(last, output, -1):
        layers[last - site].append((site, site - 1))
    if length > 1:
        layers[(length - 1) // 2].append((output - 1, output))
    return output


def schedule(width, groups):
    """Return layers of (control, target) gates and one zero-based output per contiguous group."""
    if not 1 <= groups <= width:
        raise ValueError("Expected 1 <= groups <= width")
    base, extra = divmod(width, groups)
    longest = base + (extra > 0)
    depth = 0 if longest == 1 else (longest + 1) // 2
    layers = [[] for _ in range(depth)]
    outputs = []
    start = 0
    for group in range(groups):
        length = base + (group < extra)
        outputs.append(_compress(layers, start, length))
        start += length
    return layers, outputs


def _pull_back(width, layers, outputs):
    # Bit g at a site indicates that the pulled-back Z of output g acts there.
    masks = [0] * width
    for group, site in enumerate(outputs):
        if not 0 <= site < width or masks[site]:
            raise ArithmeticError("Invalid parity output")
        masks[site] = 1 << group
    for layer in reversed(layers):
        used = set()
        for control, target in layer:
            if not (0 <= control < width and 0 <= target < width and abs(control - target) == 1):
                raise ArithmeticError("CNOT must act on neighbors inside the block")
            if control in used or target in used:
                raise ArithmeticError("Overlapping gates in a layer")
            used.update((control, target))
            masks[control] ^= masks[target]
    return masks


def verify(width, groups):
    """Check resources and each output's Z support under reverse CNOT conjugation."""
    layers, outputs = schedule(width, groups)
    expected_depth = 0 if width == groups else (width + 2 * groups - 1) // (2 * groups)
    if len(layers) != expected_depth or sum(map(len, layers)) != width - groups:
        raise ArithmeticError("Unexpected circuit depth or gate count")
    if len(outputs) != groups:
        raise ArithmeticError("Wrong number of parity outputs")
    masks = _pull_back(width, layers, outputs)
    base, extra = divmod(width, groups)
    for group in range(groups):
        start = base * group + min(group, extra)
        end = base * (group + 1) + min(group + 1, extra)
        if masks[start:end] != [1 << group] * (end - start):
            raise ArithmeticError(f"Incorrect input support of group {group}")
