# cython: language_level=3
# distutils: language=c++
"""Compact CSR storage and native batch operations for ambiguous ICRA reads."""

import numpy as np
cimport cython
from libc.stdint cimport int32_t, int64_t

cdef extern from "packed_kernel.hpp" namespace "sgv":
    bint has_avx2() noexcept nogil
    void weighted(const int32_t*, const double*, const double*, double*, int64_t, bint) noexcept nogil
    bint normalize(const int64_t*, const int64_t*, const double*, double*, int64_t, double) noexcept nogil
    void accumulate(const int64_t*, const double*, int64_t, const int32_t*, const int64_t*,
                    const int64_t*, const int64_t*, const int64_t*, const double*, const double*,
                    int64_t, double*) noexcept nogil


def simd_available():
    return bool(has_avx2())


cdef class PackedAmbiguous:
    cdef int64_t[::1] rrids, offsets, unique_offsets, indices, pos1, pos2
    cdef int32_t[::1] dest
    cdef double[::1] quality
    cdef set active_dids
    cdef bint use_simd

    @cython.boundscheck(False)
    @cython.wraparound(False)
    def __init__(self, dict reads, bint use_simd=True):
        cdef int64_t nrows = len(reads), total = sum(len(m) for m in reads.values())
        cdef int64_t i = 0, u = 0, row = 0, rrid, position1, position2, did, j
        cdef double qual
        cdef dict last
        self.rrids = np.empty(nrows, dtype=np.int64)
        self.offsets = np.empty(nrows + 1, dtype=np.int64)
        self.unique_offsets = np.empty(nrows + 1, dtype=np.int64)
        self.indices = np.empty(total, dtype=np.int64)
        self.pos1 = np.empty(total, dtype=np.int64)
        self.pos2 = np.empty(total, dtype=np.int64)
        self.dest = np.empty(total, dtype=np.int32)
        self.quality = np.empty(total, dtype=np.float64)
        self.active_dids = set()
        self.use_simd = use_simd
        self.offsets[0] = self.unique_offsets[0] = 0
        for rrid, mappings in reads.items():
            self.rrids[row] = rrid
            last = {}
            for qual, position1, position2, did in mappings:
                if did < 0 or did > 2147483647:
                    raise OverflowError('Destination ID exceeds packed range')
                self.pos1[i] = position1
                self.pos2[i] = position2
                self.dest[i] = <int32_t>did
                self.active_dids.add(did)
                self.quality[i] = qual
                # The legacy dict retains first-key order, with the last weight.
                last[did, position1, position2] = i
                i += 1
            for j in last.values():
                self.indices[u] = j
                u += 1
            row += 1
            self.offsets[row] = i
            self.unique_offsets[row] = u
        if u == 0:
            self.indices = np.empty(0, dtype=np.int64)
        elif u < total:
            self.indices = np.asarray(self.indices[:u]).copy()

    @property
    def storage_bytes(self):
        return 8 * (self.rrids.shape[0] + self.offsets.shape[0] + self.unique_offsets.shape[0] +
                    self.indices.shape[0] + self.pos1.shape[0] + self.pos2.shape[0] +
                    self.quality.shape[0]) + 4 * self.dest.shape[0]

    @cython.boundscheck(False)
    @cython.wraparound(False)
    def to_dict(self):
        cdef dict out = {}
        cdef int64_t row, idx
        for row in range(self.rrids.shape[0]):
            out[self.rrids[row]] = [(self.quality[idx], self.pos1[idx], self.pos2[idx], self.dest[idx])
                                    for idx in range(self.offsets[row], self.offsets[row + 1])]
        return out

    cdef double[::1] _weights(self, dict pi, object theta, bint use_theta):
        cdef int64_t n = self.dest.shape[0]
        cdef double[::1] result = np.empty(n, dtype=np.float64)
        cdef double[::1] abundance
        if n == 0:
            return result
        if not self.active_dids.issubset(pi):
            raise KeyError('Missing abundance for packed destination')
        abundance = np.zeros(max(pi) + 1, dtype=np.float64)
        for did, value in pi.items():
            abundance[did] = value * theta[did] if use_theta else value
        cdef const int32_t* dest_ptr = &self.dest[0]
        cdef const double* qual_ptr = &self.quality[0]
        cdef const double* abundance_ptr = &abundance[0]
        cdef double* result_ptr = &result[0]
        with nogil:
            weighted(dest_ptr, qual_ptr, abundance_ptr, result_ptr, n, self.use_simd)
        return result

    @cython.boundscheck(False)
    @cython.wraparound(False)
    def probabilities(self, dict pi, object theta, double epsilon, bint use_theta):
        cdef double[::1] weights = self._weights(pi, theta, use_theta)
        cdef int64_t rows = self.rrids.shape[0], n = self.indices.shape[0]
        cdef double[::1] result = np.empty(n, dtype=np.float64)
        cdef bint valid
        if n:
            with nogil:
                valid = normalize(&self.unique_offsets[0], &self.indices[0], &weights[0], &result[0], rows, epsilon)
            if not valid:
                raise ZeroDivisionError('Ambiguous read has zero total weight')
        return np.asarray(result)

    @cython.boundscheck(False)
    @cython.wraparound(False)
    def coverage(self, dict cov_dic, dict lengths, int64_t read_len, double[::1] probabilities):
        cdef int64_t n = self.indices.shape[0], size, did, count, offset = 0
        cdef double flank, binlength
        cdef double[::1] flat, view
        cdef int64_t[::1] starts, bins
        cdef double[::1] flanks, binlengths
        cdef dict out = {}
        if n == 0:
            return cov_dic
        if probabilities.shape[0] != n:
            raise ValueError('Packed probability length mismatch')
        if not self.active_dids.issubset(cov_dic):
            raise KeyError('Missing coverage for packed destination')
        size = max(cov_dic) + 1
        starts = np.zeros(size, dtype=np.int64)
        bins = np.zeros(size, dtype=np.int64)
        flanks = np.zeros(size, dtype=np.float64)
        binlengths = np.zeros(size, dtype=np.float64)
        flat = np.empty(sum(len(v) for v in cov_dic.values()), dtype=np.float64)
        for did, value in cov_dic.items():
            count = len(value)
            starts[did] = offset
            bins[did] = count
            flank = read_len if lengths[did] > read_len * 10 else max(75., lengths[did] / count)
            binlength = (lengths[did] - 2. * flank) / (count - 2)
            flanks[did] = flank
            binlengths[did] = binlength
            view = value
            flat[offset:offset + count] = view
            out[did] = np.asarray(flat[offset:offset + count])
            offset += count
        with nogil:
            accumulate(&self.indices[0], &probabilities[0], n, &self.dest[0], &self.pos1[0],
                       &self.pos2[0], &starts[0], &bins[0], &flanks[0], &binlengths[0], read_len, &flat[0])
        return out

    @cython.boundscheck(False)
    @cython.wraparound(False)
    def final_delta(self, dict pi, object theta, double epsilon, bint use_theta,
                    dict rrid_to_rid, dict did_to_dest):
        cdef double[::1] weights = self._weights(pi, theta, use_theta)
        cdef int64_t row, i, begin, end
        cdef double denom, retained, quals
        cdef list out = [], mappings, kept
        for row in range(self.rrids.shape[0]):
            begin, end = self.offsets[row], self.offsets[row + 1]
            denom = retained = quals = 0.
            for i in range(begin, end):
                denom += weights[i]
            kept = []
            for i in range(begin, end):
                if weights[i] / denom >= epsilon:
                    kept.append(i)
                    retained += weights[i]
                    quals += self.quality[i]
            mappings = []
            for i in kept:
                mappings.append((did_to_dest[self.dest[i]], self.pos1[i], self.pos2[i],
                                 weights[i] / retained, self.quality[i] / quals))
            out.append((rrid_to_rid[self.rrids[row]], tuple(mappings)))
        return out
