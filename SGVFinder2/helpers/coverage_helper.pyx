# cython: language_level=3
"""Compiled equivalent of ReadContainer's scalar coverage update."""

cimport cython


@cython.boundscheck(False)
@cython.wraparound(False)
cdef void _add_end(double[::1] covmap, long pos, long avg_read_length,
                   double koef, double flank_size, double binlength):
    cdef Py_ssize_t numbins = covmap.shape[0]
    cdef long end = pos + avg_read_length
    cdef Py_ssize_t start_bin = <Py_ssize_t>(pos / binlength - flank_size / binlength + 1)
    cdef Py_ssize_t end_bin = <Py_ssize_t>(end / binlength - flank_size / binlength + 1)
    cdef Py_ssize_t i

    if start_bin < 0:
        start_bin = 0
    if start_bin > numbins - 1:
        start_bin = numbins - 1
    if end_bin > numbins - 1:
        end_bin = numbins - 1
    if start_bin < end_bin:
        if 0 < start_bin < numbins - 1:
            covmap[start_bin] += koef * ((binlength - ((pos - flank_size) % binlength)) / avg_read_length)
        if end_bin < numbins - 1:
            covmap[end_bin] += koef * (((end - flank_size) % binlength) / avg_read_length)
        for i in range(start_bin + 1, end_bin):
            covmap[i] += koef * binlength / avg_read_length
    else:
        covmap[start_bin] += koef


cpdef void add_read(double[::1] covmap, long pos1, long pos2,
                    long avg_read_length, double koef, long length):
    cdef Py_ssize_t numbins = covmap.shape[0]
    cdef double flank_size, binlength
    if length > avg_read_length * 10:
        flank_size = avg_read_length
    else:
        flank_size = max(75., length / <double>numbins)
    binlength = (length - flank_size * 2.) / (numbins - 2)
    if pos2 > -1:
        koef /= 2.
        _add_end(covmap, pos2, avg_read_length, koef, flank_size, binlength)
    _add_end(covmap, pos1, avg_read_length, koef, flank_size, binlength)


cpdef dict ambiguous_delta(dict reads, dict pi, object theta, double epsilon, bint use_theta):
    """Normalize ambiguous mappings in place, preserving key and summation order."""
    cdef dict delta = {}, weights
    cdef object rrid, mappings, key, did, pos1, pos2
    cdef double qual, abundance, value, denom
    cdef list removed
    for rrid, mappings in reads.items():
        weights = {}
        for qual, pos1, pos2, did in mappings:
            abundance = pi[did]
            if use_theta:
                abundance *= <double>theta[did]
            weights[did, pos1, pos2] = abundance * qual
        denom = sum(weights.values())
        removed = [key for key, value in weights.items() if not value / denom >= epsilon]
        if removed:
            for key in removed:
                del weights[key]
            denom = sum(weights.values())
        for key, value in weights.items():
            weights[key] = value / denom
        delta[rrid] = weights
    return delta
