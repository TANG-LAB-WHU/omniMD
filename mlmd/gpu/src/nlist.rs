//! Cell-list neighbor search with DeePMD semantics (plan I-1).
//!
//! Atoms are binned on the host (counting sort over a grid whose cells are at
//! least `rcut` wide); a GPU block of a few warps per center then scans the
//! stencil of cells, including periodic images, into shared memory and
//! selects like DeePMD-kit 3 (`build_neighbor_list`): the `sum(sel)` nearest
//! neighbors of any type, then at most `sel[type]` of each type, ordered by
//! (distance, atom, delta). Centers with more neighbors than the shared
//! buffer holds fall back to one thread with insertion into the slots, which
//! gives the same result. Neighbors beyond `sel` are dropped like DeePMD's
//! `format_nlist`, and the full per-type counts and the minimum distance are
//! kept for `dp neighbor-stat`.
//!
//! Small periodic boxes are handled by widening the stencil: offsets map to
//! distinct (cell, image) pairs, so every image within the cutoff is visited
//! once, however many images that takes.
use crate::{cuda_error, Device};
use cudarc::driver::{
    CudaFunction, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, LaunchConfig, PushKernelArg,
};
use omnimd_ml_contract::{Error, Result};
use std::sync::Arc;

const SOURCE: &str = r#"
#define FULL_MASK 0xffffffffu
// Status bits of a center.
#define COINCIDENT 1
#define TRUNCATED 2

__device__ bool before(double r, int j, const double* d, double r2, int j2, const double* d2) {
    if (r != r2) return r < r2;
    if (j != j2) return j < j2;
    for (int a = 0; a < 3; ++a) if (d[a] != d2[a]) return d[a] < d2[a];
    return false;
}

__device__ int floor_div(int a, int n) { return a >= 0 ? a / n : -((-a + n - 1) / n); }

// Stencil offset -> (cell, periodic image q); false when outside an open box.
__device__ bool stencil_cell(const int* ci, const int* o, const int* n, int periodic, int* cell, int* q) {
    int c[3];
    for (int a = 0; a < 3; ++a) {
        int raw = ci[a] + o[a];
        if (periodic) {
            q[a] = floor_div(raw, n[a]);
            c[a] = raw - q[a] * n[a];
        } else {
            q[a] = 0;
            c[a] = raw;
            if (raw < 0 || raw >= n[a]) return false;
        }
    }
    *cell = (c[0] * n[1] + c[1]) * n[2] + c[2];
    return true;
}

// The next stencil offset along an axis of `n` cells: the next cell, or in a
// periodic box the first cell of the next image.
__device__ void next_offset(int* c, int* q, int n, int periodic) {
    if (++*c == n && periodic) {
        *c = 0;
        ++*q;
    }
}

__device__ void image_delta(const double* pos, const double* lattice, const double* pi, int j,
        const int* q, double* d) {
    for (int a = 0; a < 3; ++a) {
        double shift = q[0] * lattice[a] + q[1] * lattice[3 + a] + q[2] * lattice[6 + a];
        d[a] = pos[3 * (long long)j + a] + shift - pi[a];
    }
}

__device__ int pack_image(const int* q) {
    return (q[0] + 512) | ((q[1] + 512) << 10) | ((q[2] + 512) << 20);
}

__device__ void unpack_image(int packed, int* q) {
    for (int a = 0; a < 3; ++a) q[a] = ((packed >> (10 * a)) & 1023) - 512;
}

// One thread does a whole center, in two scans over the stencil. The first
// keeps the `slots` nearest neighbors of any type, sorted, in the output
// arrays; its last entry is the selection threshold. The second starts over
// and inserts the neighbors at or inside the threshold into the sorted
// per-type segments, at most sel[t] each. Used when a center has more
// neighbors than the shared buffer of its block holds.
__device__ void serial_center(int i,
        const double* pos, const int* types, const int* cell_of, const int* cell_start,
        const int* cell_atoms, const double* lattice, int ntypes, const int* n,
        const int* reach, int periodic, double rcut, const int* sel, const int* offset, int slots,
        int* index, double* delta, double* dist, int* count, double* min_dist, int* flags,
        int* mirror) {
    long long base = (long long)i * slots;
    int status = 0;
    const double infinity = __longlong_as_double(0x7ff0000000000000LL);
    for (int t = 0; t < ntypes; ++t) count[(long long)i * ntypes + t] = 0;
    double best = infinity;
    const double* pi = pos + 3 * (long long)i;
    int ci[3] = {cell_of[3 * i], cell_of[3 * i + 1], cell_of[3 * i + 2]};
    int total = 0, limit_j = 0;
    double limit_r = infinity, limit_d[3] = {0.0, 0.0, 0.0};
    for (int pass = 0; pass < 2; ++pass) {
        for (int s = 0; s < slots; ++s) {
            index[base + s] = -1;
            dist[base + s] = infinity;
            for (int a = 0; a < 3; ++a) delta[(base + s) * 3 + a] = 0.0;
        }
        for (int ox = -reach[0]; ox <= reach[0]; ++ox)
        for (int oy = -reach[1]; oy <= reach[1]; ++oy)
        for (int oz = -reach[2]; oz <= reach[2]; ++oz) {
            int o[3] = {ox, oy, oz}, q[3], cell;
            if (!stencil_cell(ci, o, n, periodic, &cell, q)) continue;
            for (int k = cell_start[cell]; k < cell_start[cell + 1]; ++k) {
                int j = cell_atoms[k];
                if (j == i && q[0] == 0 && q[1] == 0 && q[2] == 0) continue;
                double d[3];
                image_delta(pos, lattice, pi, j, q, d);
                double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
                if (!(r2 < rcut * rcut)) continue;
                double r = sqrt(r2);
                if (r <= 1e-12) { status |= COINCIDENT; continue; }
                int t = types[j];
                // Segment to insert into: all slots, then the slots of type t.
                long long first = base;
                int capacity = slots, filled;
                if (pass == 0) {
                    count[(long long)i * ntypes + t] += 1;
                    if (r < best) best = r;
                    filled = min(total, slots);
                    ++total;
                } else {
                    if (sel[t] == 0 || before(limit_r, limit_j, limit_d, r, j, d)) continue;
                    first = base + offset[t];
                    capacity = sel[t];
                    filled = 0;
                    while (filled < capacity && index[first + filled] >= 0) ++filled;
                }
                int p = filled;
                if (filled == capacity) {
                    // Full segment: the new neighbor must beat the last entry.
                    long long last = first + capacity - 1;
                    if (!before(r, j, d, dist[last], index[last], delta + 3 * last)) continue;
                    p = capacity - 1;
                }
                while (p > 0) {
                    long long prev = first + p - 1;
                    if (!before(r, j, d, dist[prev], index[prev], delta + 3 * prev)) break;
                    dist[prev + 1] = dist[prev];
                    index[prev + 1] = index[prev];
                    for (int a = 0; a < 3; ++a) delta[3 * (prev + 1) + a] = delta[3 * prev + a];
                    --p;
                }
                long long at = first + p;
                dist[at] = r;
                index[at] = j;
                for (int a = 0; a < 3; ++a) delta[3 * at + a] = d[a];
            }
        }
        if (pass == 0 && total > slots) {
            long long last = base + slots - 1;
            limit_r = dist[last];
            limit_j = index[last];
            for (int a = 0; a < 3; ++a) limit_d[a] = delta[3 * last + a];
        }
    }
    min_dist[i] = best;
    for (int t = 0; t < ntypes; ++t)
        if (count[(long long)i * ntypes + t] > sel[t]) status |= TRUNCATED;
    flags[i] = status;
    if (mirror) mirror[i] = status;
}

// Adds to `overall` and `rank` the candidates at exactly the distance of
// candidate `e` that come before it: those of a lower atom index, and images
// of the same atom with a smaller delta.
__device__ __noinline__ void break_ties(int e, int total, const long long* key, const int* cj,
        const int* cimg, const int* ctype, const double* pos, const double* lattice,
        const double* pi, const double* de, int* overall, int* rank) {
    const double* cr = (const double*)key;
    for (int f = 0; f < total; ++f) {
        if (f == e || key[f] != key[e]) continue;
        double df[3];
        int qf[3];
        unpack_image(cimg[f], qf);
        image_delta(pos, lattice, pi, cj[f], qf, df);
        if (before(cr[f], cj[f], df, cr[e], cj[e], de)) {
            *overall += 1;
            if (ctype[f] == ctype[e]) *rank += 1;
        }
    }
}

// One block of a few warps per center, in three steps. The warps first scan
// the stencil's cells in single precision, each warp a share of its columns
// (the cells along the last axis at one pair of offsets along the first
// two), and append every atom within the cutoff plus a margin (which covers
// the rounding of that arithmetic, so no neighbor is lost) to the block's
// shared buffer: a ballot and popc place a batch of 32 atoms, and one atomic
// add on the count of candidates gives the batch its place. The few
// candidates are then measured in double precision, which decides exactly as
// a scan in double precision would. Last, each thread ranks candidates by
// (distance, atom, delta), overall and within their type, and writes those
// among the `slots` nearest overall and the sel[t] nearest of their type
// straight to their slots. A slot follows from the ranks alone, so the order
// in which the warps filled the buffer does not matter: every count of warps
// gives the same list, bit for bit. Same result as `serial_center`, which
// takes over when the buffer would overflow.
//
// Double precision is scarce on the device (about 1/64 of the single
// precision rate), so it is kept to the candidates, and distances are ranked
// by their bit patterns: positive doubles order like integers.
//
// A warp's share of the scan is its work from end to end, so a center waits
// for every operation of the longest share. Hence the several warps: few
// centers leave most of the device idle, and the blocks of many still fit
// it side by side. (On an RTX 4090, launched back to back, the kernel took
// 19.7 microseconds for 88 atoms to 6 A with one warp per center and takes
// 12.8 with four; 114 and 108 for 5,632 atoms. See `WARPS_PER_CENTER`.)
// A division by the cells of an axis takes a warp as long as fourteen
// multiply-adds (`arithmetic_costs` in `tests/costs.rs`), so the stencil is
// also walked without one for each of its cells: along an axis the cell and
// the image of the first offset come from one division and those of the
// others by steps (`next_offset`). Along the last axis the cells of one
// image lie one after the other in the grid, and so do their atoms, so they
// are scanned as one run of atoms: fewer bounds to read and fuller batches
// for the lanes. (On an RTX 4090 a search of 88 atoms to 6 A, with its
// packing and a wait for the device, took 37 microseconds with a division
// for every axis of every cell and 30 without, one warp per center; one of
// 5,632 atoms took 313 and 280: `neighbor_search_costs` in
// `tests/costs.rs`.)
//
// The atoms may belong to several systems that do not see each other (a
// batch of frames): every system has a cell and a grid of its own, and a
// center scans the cells of its system only. Atom indices are positions in
// the one list of all atoms throughout.
//
// `packed` is the per-search input in one buffer. As doubles: the lattice
// [9] of every system, then the positions [natoms][3]. Then in four-byte
// entries: a header of HEADER entries per system (as floats the lattice [9]
// and the square of the cutoff plus the scan margin; as ints the cells per
// axis [3], the stencil reach [3], whether it is periodic, its first cell
// and whether its image offsets fit `pack_image`); as floats the positions
// in cell order, so the scan reads them in sequence; then as ints the cell
// of each atom [natoms][3], the atoms in cell order [natoms] (those of a
// system together), the system of each atom [natoms] and the first entry of
// each cell [cells + 1] (the cells of a system together, a system's last
// cell ending where the next system starts). `tables` is [sel | first slot
// of each type]. Every center writes all of its outputs, including its
// status bits to `flags` and, when given, `mirror`.
#define HEADER 20
extern "C" __global__ void neighbor_search(
        const double* packed, const int* types, const int* tables, int natoms, int ntypes,
        int systems, double rcut, int slots, int capacity,
        int* index, double* delta, double* dist, int* count, double* min_dist, int* flags,
        int* mirror) {
    extern __shared__ double smem[];
    int warps = blockDim.x >> 5, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int tid = threadIdx.x, threads = blockDim.x;
    int i = blockIdx.x;
    if (i >= natoms) return;
    const double* pos = packed + 9 * (long long)systems;
    const int* headers = (const int*)(pos + 3 * (long long)natoms);
    const float* pos_f = (const float*)(headers + HEADER * (long long)systems);
    const int* cell_of = (const int*)(pos_f + 3 * (long long)natoms);
    const int* cell_atoms = cell_of + 3 * (long long)natoms;
    const int* system_of = cell_atoms + natoms;
    int system = system_of[i];
    const double* lattice = packed + 9 * (long long)system;
    const int* header = headers + HEADER * (long long)system;
    const float* lattice_f = (const float*)header;
    float wide2 = lattice_f[9];
    int n[3] = {header[10], header[11], header[12]};
    int reach[3] = {header[13], header[14], header[15]};
    int sx = reach[0], sy = reach[1], sz = reach[2], periodic = header[16];
    // The cells of this system.
    const int* cell_start = system_of + natoms + header[17];
    // Image offsets too large to pack: nothing is buffered and the center
    // goes to the serial path.
    int room = header[18] ? capacity : 0;
    const int* sel = tables;
    const int* offset = tables + ntypes;
    // Per block: r[capacity] and the nearest distance each warp found
    // [warps] as doubles, then as ints j, packed image and type [capacity],
    // the per-type counts [ntypes] and the candidates found so far.
    double* cr = smem;
    double* nearest = cr + capacity;
    int* cj = (int*)(nearest + warps);
    int* cimg = cj + capacity;
    int* ctype = cimg + capacity;
    int* cnt = ctype + capacity;
    int* found = cnt + ntypes;
    for (int t = tid; t < ntypes; t += threads) cnt[t] = 0;
    if (tid == 0) *found = 0;
    __syncthreads();
    const double* pi = pos + 3 * (long long)i;
    float pi_f[3] = {(float)pi[0], (float)pi[1], (float)pi[2]};
    int ci[3] = {cell_of[3 * i], cell_of[3 * i + 1], cell_of[3 * i + 2]};
    // The cell and the image of the first offset along each axis.
    int c0[3], q0[3];
    for (int a = 0; a < 3; ++a) {
        int raw = ci[a] - reach[a];
        q0[a] = periodic ? floor_div(raw, n[a]) : 0;
        c0[a] = raw - q0[a] * n[a];
    }
    // The warps take the columns of the stencil in turn.
    int column = 0;
    for (int ox = -sx, cx = c0[0], qx = q0[0]; ox <= sx; ++ox, next_offset(&cx, &qx, n[0], periodic))
    for (int oy = -sy, cy = c0[1], qy = q0[1]; oy <= sy; ++oy, next_offset(&cy, &qy, n[1], periodic)) {
        if (column++ % warps != warp) continue;
        // Outside an open box.
        if (cx < 0 || cx >= n[0] || cy < 0 || cy >= n[1]) continue;
        // Along the last axis: `left` offsets to go from cell `cz` of image
        // `qz`, a run of `cells` of them at a time.
        int cz = c0[2], qz = q0[2];
        for (int left = 2 * sz + 1, cells = 1; left > 0; left -= cells, cz += cells) {
            if (cz == n[2] && periodic) {
                cz = 0;
                ++qz;
            }
            cells = 1;
            if (cz < 0 || cz >= n[2]) continue;
            cells = min(left, n[2] - cz);
            int q[3] = {qx, qy, qz}, cell = (cx * n[1] + cy) * n[2] + cz;
            bool self_image = q[0] == 0 && q[1] == 0 && q[2] == 0;
            int image = pack_image(q);
            float shift[3];
            for (int a = 0; a < 3; ++a)
                shift[a] = q[0] * lattice_f[a] + q[1] * lattice_f[3 + a] + q[2] * lattice_f[6 + a]
                           - pi_f[a];
            int end = cell_start[cell + cells];
            for (int k0 = cell_start[cell]; k0 < end; k0 += 32) {
                int k = k0 + lane, j = -1;
                bool near = false;
                if (k < end) {
                    j = cell_atoms[k];
                    const float* pj = pos_f + 3 * (long long)k;
                    float dx = pj[0] + shift[0], dy = pj[1] + shift[1], dz = pj[2] + shift[2];
                    // Negated, so a sum that is not a number goes on to the exact pass.
                    near = !(j == i && self_image) && !(dx * dx + dy * dy + dz * dz >= wide2);
                }
                unsigned mask = __ballot_sync(FULL_MASK, near);
                int start = 0;
                if (lane == 0 && mask) start = atomicAdd(found, __popc(mask));
                start = __shfl_sync(FULL_MASK, start, 0);
                if (near) {
                    int at = start + __popc(mask & ((1u << lane) - 1u));
                    if (at < room) {
                        cj[at] = j;
                        cimg[at] = image;
                    }
                }
            }
        }
    }
    __syncthreads();
    int total = *found;
    if (total > room) {
        if (tid == 0)
            serial_center(i, pos, types, cell_of, cell_start, cell_atoms, lattice, ntypes, n, reach,
                          periodic, rcut, sel, offset, slots, index, delta, dist, count, min_dist,
                          flags, mirror);
        return;
    }
    // The candidates in double precision. Those outside the cutoff stay in
    // the buffer with an infinite distance and no type.
    const double infinity = __longlong_as_double(0x7ff0000000000000LL);
    double best = infinity;
    bool touching = false;
    for (int e = tid; e < total; e += threads) {
        int j = cj[e], q[3], t = -1;
        double d[3], r = infinity;
        unpack_image(cimg[e], q);
        image_delta(pos, lattice, pi, j, q, d);
        double r2 = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if (r2 < rcut * rcut) {
            double root = sqrt(r2);
            if (root <= 1e-12) touching = true;
            else {
                r = root;
                t = types[j];
                best = fmin(best, r);
                atomicAdd(&cnt[t], 1);
            }
        }
        cr[e] = r;
        ctype[e] = t;
    }
    for (int offset_ = 16; offset_ > 0; offset_ >>= 1)
        best = fmin(best, __shfl_down_sync(FULL_MASK, best, offset_));
    if (lane == 0) nearest[warp] = best;
    // A barrier: the counts, distances and types are all in.
    bool coincident = __syncthreads_or(touching);
    long long base = (long long)i * slots;
    for (int s = tid; s < slots; s += threads) {
        index[base + s] = -1;
        dist[base + s] = infinity;
        for (int a = 0; a < 3; ++a) delta[(base + s) * 3 + a] = 0.0;
    }
    bool over = false;
    for (int t = tid; t < ntypes; t += threads) {
        count[(long long)i * ntypes + t] = cnt[t];
        over |= cnt[t] > sel[t];
    }
    // A barrier too: every slot is emptied before any is filled.
    bool truncated = __syncthreads_or(over);
    if (tid == 0) {
        for (int w = 1; w < warps; ++w) best = fmin(best, nearest[w]);
        int status = (coincident ? COINCIDENT : 0) | (truncated ? TRUNCATED : 0);
        min_dist[i] = best;
        flags[i] = status;
        if (mirror) mirror[i] = status;
    }
    // Distances as integers: for positive doubles the order is the same.
    // Candidates at exactly the distance of `e` are only counted here; the
    // rare ties are decided afterwards, in a function of their own, so that
    // their double precision arithmetic stays out of this loop (inlined, the
    // compiler runs it for every pair and discards the result).
    const long long* key = (const long long*)cr;
    for (int e = tid; e < total; e += threads) {
        int t = ctype[e];
        if (t < 0 || sel[t] == 0) continue;
        long long ke = key[e];
        int rank = 0, overall = 0, ties = 0;
        for (int f = 0; f < total; ++f) {
            long long kf = key[f];
            int nearer = kf < ke;
            ties += kf == ke;
            overall += nearer;
            rank += nearer & (ctype[f] == t);
        }
        double re = cr[e], de[3];
        int je = cj[e], qe[3];
        unpack_image(cimg[e], qe);
        image_delta(pos, lattice, pi, je, qe, de);
        // `e` itself is one of the ties.
        if (ties > 1)
            break_ties(e, total, key, cj, cimg, ctype, pos, lattice, pi, de, &overall, &rank);
        if (overall < slots && rank < sel[t]) {
            long long at = base + offset[t] + rank;
            index[at] = je;
            dist[at] = re;
            for (int a = 0; a < 3; ++a) delta[3 * at + a] = de[a];
        }
    }
}
"#;

/// The packing of the search's input on the device, for one periodic system
/// (see [`NeighborSearch::device_pack_atoms`]): three kernels write the
/// words that `fill` writes on the host, from the positions as the search
/// receives them. A module of its own, so that `neighbor_search` and its
/// source stay as they are.
///
/// The arithmetic of `pack_place` is `Shape::place`'s, operation for
/// operation: every product and sum goes through `__dmul_rn` and
/// `__dadd_rn`, which the compiler never fuses into one multiply-add, in the
/// host's order (`Iterator::sum` of three products starts from -0.0, so it
/// is their plain sum, first to last). The wrapped positions and the cells
/// are then the host's to the bit.
///
/// The order of the atoms within a cell is not `fill`'s: the cursors place
/// them as the threads arrive, where `fill` places them in ascending order.
/// The search ranks its candidates by (distance, atom, delta) and fills its
/// slots from those ranks alone, so its list is the same to the bit.
const PACK_SOURCE: &str = r#"
#define FULL_MASK 0xffffffffu
#define HEADER 20
// Arguments by value: the nine entries of a matrix by rows, the cells of the
// grid along each axis, and the header of the system.
struct Matrix { double v[9]; };
struct Grid { int v[3]; };
struct Header { int v[HEADER]; };

// The four-byte entries of the input of one system (see `neighbor_search`),
// which follow its lattice and its positions.
__device__ int* entries(double* packed, int natoms) {
    return (int*)(packed + 9 + 3 * (long long)natoms);
}

// A thread an atom: its fractional coordinates by the inverse lattice,
// wrapped into the cell; its wrapped position, its cell and its system (0)
// into the input; and one more atom in the count of its cell.
extern "C" __global__ void pack_place(
        const double* raw, double* packed, int* counts, int natoms,
        Matrix inverse, Matrix lattice, Grid grid) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= natoms) return;
    double* pos = packed + 9;
    int* cell_of = entries(packed, natoms) + HEADER + 3 * (long long)natoms;
    int* system_of = cell_of + 4 * (long long)natoms;
    const double* p = raw + 3 * i;
    double f[3];
    int c[3];
    for (int b = 0; b < 3; ++b) {
        double v = __dadd_rn(
            __dadd_rn(__dmul_rn(p[0], inverse.v[b]), __dmul_rn(p[1], inverse.v[3 + b])),
            __dmul_rn(p[2], inverse.v[6 + b]));
        v = v - floor(v);
        if (v >= 1.0) v = 0.0;
        f[b] = v;
        // A fraction that is not a number takes cell 0, as the host's cast
        // does; no index leaves the grid.
        int at = v == v ? (int)__dmul_rn(v, (double)grid.v[b]) : 0;
        c[b] = max(0, min(at, grid.v[b] - 1));
    }
    for (int a = 0; a < 3; ++a) {
        pos[3 * i + a] = __dadd_rn(
            __dadd_rn(__dmul_rn(f[0], lattice.v[a]), __dmul_rn(f[1], lattice.v[3 + a])),
            __dmul_rn(f[2], lattice.v[6 + a]));
        cell_of[3 * i + a] = c[a];
    }
    system_of[i] = 0;
    atomicAdd(&counts[(c[0] * grid.v[1] + c[1]) * grid.v[2] + c[2]], 1);
}

// One block: the first entry of each cell from the counts, with the entry
// past the last; the lattice, the header and the pad half of the last word;
// a cursor for each cell; and the counts back to zero for the next search.
// Each thread takes a run of cells. The atoms before its run are those of
// the threads before it: summed within its warp by shuffles, and over the
// warps before it from their totals in shared memory.
extern "C" __global__ void pack_starts(
        double* packed, int* counts, int* cursor, int natoms, int cells,
        Matrix lattice, Header header) {
    __shared__ int totals[32];
    int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, threads = blockDim.x;
    int* halves = entries(packed, natoms);
    int* cell_start = halves + HEADER + 8 * (long long)natoms;
    if (tid < 9) packed[tid] = lattice.v[tid];
    if (tid < HEADER) halves[tid] = header.v[tid];
    int per = (cells + threads - 1) / threads;
    int lo = min(tid * per, cells), hi = min(lo + per, cells);
    int sum = 0;
    for (int k = lo; k < hi; ++k) sum += counts[k];
    int scan = sum;
    for (int d = 1; d < 32; d <<= 1) {
        int up = __shfl_up_sync(FULL_MASK, scan, d);
        if (lane >= d) scan += up;
    }
    if (lane == 31) totals[warp] = scan;
    __syncthreads();
    int run = scan - sum;
    for (int w = 0; w < warp; ++w) run += totals[w];
    for (int k = lo; k < hi; ++k) {
        int atoms = counts[k];
        cell_start[k] = run;
        cursor[k] = run;
        counts[k] = 0;
        run += atoms;
    }
    if (tid == 0) {
        cell_start[cells] = natoms;
        // The half of the last word past the entries, when there is one.
        if ((HEADER + 8 * (long long)natoms + cells + 1) & 1) cell_start[cells + 1] = 0;
    }
}

// A thread an atom: the next place of its cell, where its index and its
// position as floats go.
extern "C" __global__ void pack_cells(double* packed, int* cursor, int natoms, Grid grid) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= natoms) return;
    const double* pos = packed + 9;
    int* halves = entries(packed, natoms);
    float* pos_f = (float*)(halves + HEADER);
    const int* cell_of = halves + HEADER + 3 * (long long)natoms;
    int* cell_atoms = halves + HEADER + 6 * (long long)natoms;
    int cell = (cell_of[3 * i] * grid.v[1] + cell_of[3 * i + 1]) * grid.v[2] + cell_of[3 * i + 2];
    long long k = atomicAdd(&cursor[cell], 1);
    for (int a = 0; a < 3; ++a) pos_f[3 * k + a] = (float)pos[3 * i + a];
    cell_atoms[k] = (int)i;
}
"#;

/// Simulation cell: rows are lattice vectors (Å), as in `Frame::cell`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cell {
    Open,
    Periodic([[f64; 3]; 3]),
}

/// `dp neighbor-stat` numbers for one frame.
#[derive(Clone, Debug, PartialEq)]
pub struct NeighborStats {
    /// Largest per-type neighbor count within `rcut` over all centers.
    pub max_count: Vec<usize>,
    /// Smallest neighbor distance (infinite when no pair is within `rcut`).
    pub min_distance: f64,
}

/// Fixed-capacity neighbor slots, `sel[t]` per neighbor type in type order.
pub struct NeighborList {
    pub natoms: usize,
    pub sel: Vec<usize>,
    pub slots: usize,
    /// `[natoms]` atom types, as given to the search.
    pub types: CudaSlice<i32>,
    /// `[natoms][slots]`, -1 for an empty slot.
    pub index: CudaSlice<i32>,
    /// `[natoms][slots][3]`, image-shifted `r_j - r_i`; zero in empty slots.
    pub delta: CudaSlice<f64>,
    /// `[natoms][slots]`, the length of `delta`; infinite in empty slots.
    /// Later kernels read it instead of taking the square root again.
    pub dist: CudaSlice<f64>,
    /// `[natoms][ntypes]` neighbors within `rcut` before truncation to `sel`.
    pub count: CudaSlice<i32>,
    /// `[natoms]` nearest-neighbor distance.
    pub min_distance: CudaSlice<f64>,
    /// `[natoms]` status bits ([`COINCIDENT`], [`TRUNCATED`]), read by `check`
    /// so a search never syncs.
    flags: CudaSlice<i32>,
}

/// Status bit of a center with another atom within 1e-12 Å.
pub const COINCIDENT: i32 = 1;
/// Status bit of a center with more neighbors of some type than `sel`.
pub const TRUNCATED: i32 = 2;

/// A neighbor search that keeps its device buffers between calls. Searching
/// a system of the same size again costs one upload and one launch, against
/// fifteen device calls for a search from nothing.
pub struct NeighborSearch {
    rcut: f64,
    sel: Vec<usize>,
    slots: usize,
    /// Host copy of the packed kernel input, reused between calls, and the
    /// memory of putting it together.
    words: Vec<u64>,
    scratch: Scratch,
    /// Warps of the block of a center.
    warps: usize,
    /// The fewest atoms of one periodic system whose input the device packs
    /// (see [`Self::device_pack_atoms`]): what was set, and this search's
    /// default.
    device_pack_atoms: Option<usize>,
    default_pack_atoms: usize,
    /// Searches launched, and those among them packed on the device.
    searches: usize,
    device_packs: usize,
    /// For the tests of this file: the host's packing with every cell's run
    /// reversed, which the list must not depend on.
    #[cfg(test)]
    reverse_runs: bool,
    state: Option<State>,
}

/// Device side of a search, for one stream, one atom count and one number of
/// systems.
struct State {
    stream: Arc<CudaStream>,
    /// The search kernel, looked up once: the lookup hashes the source.
    function: CudaFunction,
    /// `[sel | first slot of each type]`.
    tables: CudaSlice<i32>,
    /// Host copy of `list.types`.
    types: Vec<i32>,
    systems: usize,
    packed: CudaSlice<u64>,
    /// What the packing on the device keeps, from the first search of this
    /// state that takes it.
    device_pack: Option<DevicePack>,
    list: NeighborList,
}

/// Device side of the packing on the device (`PACK_SOURCE`), for one count
/// of atoms.
struct DevicePack {
    place: CudaFunction,
    starts: CudaFunction,
    cells: CudaFunction,
    /// `[natoms]` positions as the search receives them.
    raw: CudaSlice<[f64; 3]>,
    /// The atoms of each cell and the cursor of each cell, for every cell
    /// the atoms may get (`cells_bound`).
    counts: CudaSlice<i32>,
    cursor: CudaSlice<i32>,
    /// Whether the counts are zero. `pack_starts` sets them back to zero, so
    /// a search clears them only when the last one did not get that far, or
    /// at the first.
    clean: bool,
}

/// What the host works out for a search packed on the device: all of it
/// follows from the lattice, the cutoff and the number of atoms.
struct DevicePlan {
    lattice: [f64; 9],
    inverse: [f64; 9],
    grid: [i32; 3],
    header: [u32; HEADER],
    /// The cells of the grid, and the words of the input.
    total: usize,
    length: usize,
}

impl DevicePack {
    fn new(device: &Device, natoms: usize) -> Result<Self> {
        let kernels = device.kernels();
        let bound = cells_bound(natoms, 1);
        // SAFETY: the upload writes every position before `pack_place` reads
        // it; the counts are cleared before their first use (`clean`), and
        // `pack_starts` writes the cursor of every cell that `pack_cells`
        // reads.
        unsafe {
            Ok(Self {
                place: kernels.function(PACK_SOURCE, "pack_place")?,
                starts: kernels.function(PACK_SOURCE, "pack_starts")?,
                cells: kernels.function(PACK_SOURCE, "pack_cells")?,
                raw: device.alloc_uninit(natoms)?,
                counts: device.alloc_uninit(bound)?,
                cursor: device.alloc_uninit(bound)?,
                clean: false,
            })
        }
    }
}

/// Threads of a block of `pack_place` and `pack_cells`, and of the one block
/// of `pack_starts` (32 warps, as many as its totals in shared memory).
const PACK_BLOCK: usize = 256;
const STARTS_BLOCK: usize = 1024;

impl State {
    /// Packs the input of one periodic system on the device: the upload of
    /// the positions and the three kernels of `PACK_SOURCE`.
    fn pack_on_device(
        &mut self,
        device: &Device,
        positions: &[[f64; 3]],
        plan: &DevicePlan,
    ) -> Result<()> {
        let natoms = positions.len();
        let stream = device.stream();
        let pack = match &mut self.device_pack {
            Some(pack) => pack,
            none => none.insert(DevicePack::new(device, natoms)?),
        };
        stream
            .memcpy_htod(positions, &mut pack.raw)
            .map_err(cuda_error("host-to-device copy"))?;
        if !pack.clean {
            stream
                .memset_zeros(&mut pack.counts)
                .map_err(cuda_error("clearing the cell counts"))?;
        }
        pack.clean = false;
        let (natoms_i, total_i) = (natoms as i32, plan.total as i32);
        let per_atom = LaunchConfig {
            grid_dim: (natoms.div_ceil(PACK_BLOCK) as u32, 1, 1),
            block_dim: (PACK_BLOCK as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut launch = stream.launch_builder(&pack.place);
        launch
            .arg(&pack.raw)
            .arg(&mut self.packed)
            .arg(&mut pack.counts)
            .arg(&natoms_i)
            .arg(&plan.inverse)
            .arg(&plan.lattice)
            .arg(&plan.grid);
        unsafe { launch.launch(per_atom) }
            .map(drop)
            .map_err(cuda_error("device packing launch"))?;
        let mut launch = stream.launch_builder(&pack.starts);
        launch
            .arg(&mut self.packed)
            .arg(&mut pack.counts)
            .arg(&mut pack.cursor)
            .arg(&natoms_i)
            .arg(&total_i)
            .arg(&plan.lattice)
            .arg(&plan.header);
        let one_block = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (STARTS_BLOCK as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { launch.launch(one_block) }
            .map(drop)
            .map_err(cuda_error("device packing launch"))?;
        // The counts are zero again once `pack_starts` has run.
        pack.clean = true;
        let mut launch = stream.launch_builder(&pack.cells);
        launch
            .arg(&mut self.packed)
            .arg(&mut pack.cursor)
            .arg(&natoms_i)
            .arg(&plan.grid);
        unsafe { launch.launch(per_atom) }
            .map(drop)
            .map_err(cuda_error("device packing launch"))?;
        Ok(())
    }
}

impl State {
    fn new(
        device: &Device,
        sel: &[usize],
        slots: usize,
        types: &[i32],
        systems: usize,
    ) -> Result<Self> {
        let natoms = types.len();
        // Room for the input on the largest grids these atoms can get.
        let words = packed_words(natoms, cells_bound(natoms, systems), systems);
        let mut tables: Vec<i32> = sel.iter().map(|&s| s as i32).collect();
        let mut first = 0;
        for &s in sel {
            tables.push(first as i32);
            first += s;
        }
        // Every center writes all of its outputs before anything reads them.
        let list = unsafe {
            NeighborList {
                natoms,
                sel: sel.to_vec(),
                slots,
                types: device.upload(types)?,
                index: device.alloc_uninit(natoms * slots)?,
                delta: device.alloc_uninit(natoms * slots * 3)?,
                dist: device.alloc_uninit(natoms * slots)?,
                count: device.alloc_uninit(natoms * sel.len())?,
                min_distance: device.alloc_uninit(natoms)?,
                flags: device.alloc_uninit(natoms)?,
            }
        };
        Ok(Self {
            stream: device.stream().clone(),
            function: device.kernels().function(SOURCE, "neighbor_search")?,
            tables: device.upload(&tables)?,
            types: types.to_vec(),
            systems,
            packed: unsafe { device.alloc_uninit(words)? },
            device_pack: None,
            list,
        })
    }
}

/// Four-byte entries of a system's header in the kernel input.
const HEADER: usize = 20;

/// Host memory of the packing, kept between searches.
#[derive(Default)]
struct Scratch {
    /// The atoms of every system in their order: those of system `f` are
    /// `order[first[f]..first[f + 1]]`.
    order: Vec<u32>,
    first: Vec<usize>,
    /// The grid of every system.
    shapes: Vec<Shape>,
    /// The cell of each atom of the system being packed, in `order`.
    flat: Vec<u32>,
    /// Atoms a cell, then the cursors of the counting sort.
    counts: Vec<usize>,
}

/// Bins the atoms of every system and writes the kernel's input (see
/// `neighbor_search`) to `words`. `system` names the system of each atom
/// and is empty when there is one. Returns the number of cells of all grids.
fn pack(
    words: &mut Vec<u64>,
    scratch: &mut Scratch,
    positions: &[[f64; 3]],
    system: &[i32],
    cells: &[Cell],
    rcut: f64,
) -> Result<usize> {
    let (total, length) = plan(scratch, positions, system, cells, rcut)?;
    // `fill` writes every word: no zero fill unless the length changes.
    if words.len() != length {
        words.clear();
        words.resize(length, 0);
    }
    fill(words, scratch, positions, cells, rcut, total);
    Ok(total)
}

/// Groups the atoms by system and lays out the grid of every system in
/// `scratch`. Returns the number of cells of all grids and the words of the
/// kernel input.
fn plan(
    scratch: &mut Scratch,
    positions: &[[f64; 3]],
    system: &[i32],
    cells: &[Cell],
    rcut: f64,
) -> Result<(usize, usize)> {
    let (natoms, systems) = (positions.len(), cells.len());
    let Scratch {
        order,
        first,
        shapes,
        counts,
        ..
    } = scratch;
    first.clear();
    first.resize(systems + 1, 0);
    order.clear();
    if system.is_empty() {
        first[1..].fill(natoms);
        order.extend(0..natoms as u32);
    } else {
        for &of in system {
            first[of as usize + 1] += 1;
        }
        for f in 0..systems {
            first[f + 1] += first[f];
        }
        order.resize(natoms, 0);
        counts.clear();
        counts.extend_from_slice(first);
        for (atom, &of) in system.iter().enumerate() {
            order[counts[of as usize]] = atom as u32;
            counts[of as usize] += 1;
        }
    }
    shapes.clear();
    let mut total = 0;
    for (f, cell) in cells.iter().enumerate() {
        let mine = &order[first[f]..first[f + 1]];
        if mine.is_empty() {
            return Err(Error(format!(
                "system {f} of the neighbor search has no atoms"
            )));
        }
        let shape = Shape::new(positions, mine, cell, rcut)?;
        total += shape.cells.iter().product::<usize>();
        shapes.push(shape);
    }
    check_cells(natoms, total)?;
    Ok((total, packed_words(natoms, total, systems)))
}

/// Writes all of the kernel input that `plan` laid out to `words`, its
/// length: the lattices and the positions as doubles, then the four-byte
/// entries, two to a word as they lie in memory. `total` is the number of
/// cells of all grids.
fn fill(
    words: &mut [u64],
    scratch: &mut Scratch,
    positions: &[[f64; 3]],
    cells: &[Cell],
    rcut: f64,
    total: usize,
) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("sse4.1") {
        // SAFETY: the processor has SSE4.1.
        unsafe { fill_sse41(words, scratch, positions, cells, rcut, total) };
        return;
    }
    fill_any(words, scratch, positions, cells, rcut, total);
}

/// `fill` for a processor with SSE4.1, whose rounding instruction takes the
/// floor of a fractional coordinate where the x86-64 baseline calls the C
/// library: the same words, in 8% to 15% less time on a performance core of
/// an i9-14900K and 15% to 24% on an efficiency core (88 to 12,288 atoms).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn fill_sse41(
    words: &mut [u64],
    scratch: &mut Scratch,
    positions: &[[f64; 3]],
    cells: &[Cell],
    rcut: f64,
    total: usize,
) {
    fill_any(words, scratch, positions, cells, rcut, total)
}

#[inline(always)]
fn fill_any(
    words: &mut [u64],
    scratch: &mut Scratch,
    positions: &[[f64; 3]],
    cells: &[Cell],
    rcut: f64,
    total: usize,
) {
    let (natoms, systems) = (positions.len(), cells.len());
    debug_assert_eq!(words.len(), packed_words(natoms, total, systems));
    let Scratch {
        order,
        first,
        shapes,
        flat,
        counts,
    } = scratch;
    let at_positions = 9 * systems;
    let (doubles, rest) = words.split_at_mut(at_positions + 3 * natoms);
    // SAFETY: u32 has no invalid bit patterns and an alignment that divides
    // that of u64, and `rest` holds twice as many of them as it holds words.
    let halves: &mut [u32] =
        unsafe { std::slice::from_raw_parts_mut(rest.as_mut_ptr().cast(), 2 * rest.len()) };
    let at_floats = HEADER * systems;
    let at_cell_of = at_floats + 3 * natoms;
    let at_atoms = at_cell_of + 3 * natoms;
    let at_system = at_atoms + natoms;
    let at_starts = at_system + natoms;
    flat.resize(natoms, 0);
    let mut before = 0;
    for (f, (cell, shape)) in cells.iter().zip(shapes.iter()).enumerate() {
        let mine = &order[first[f]..first[f + 1]];
        let grid = shape.cells;
        let count: usize = grid.iter().product();
        let mut lattice = [0.0; 9];
        let periodic = match cell {
            Cell::Periodic(rows) => {
                for (entry, value) in lattice.iter_mut().zip(rows.iter().flatten()) {
                    *entry = *value;
                }
                true
            }
            Cell::Open => false,
        };
        for (entry, value) in doubles[9 * f..9 * f + 9].iter_mut().zip(lattice) {
            *entry = value.to_bits();
        }
        // One pass places the atoms, writes what goes in atom order, and
        // counts the atoms of each cell.
        counts.clear();
        counts.resize(count + 1, 0);
        let mut magnitude = 0.0f64;
        for (slot, &atom) in flat.iter_mut().zip(mine) {
            let atom = atom as usize;
            let (c, position) = shape.place(&positions[atom]);
            for axis in 0..3 {
                doubles[at_positions + 3 * atom + axis] = position[axis].to_bits();
                halves[at_cell_of + 3 * atom + axis] = c[axis] as u32;
            }
            if !periodic {
                magnitude = position.iter().fold(magnitude, |m, v| m.max(v.abs()));
            }
            let index = (c[0] * grid[1] + c[1]) * grid[2] + c[2];
            *slot = index as u32;
            counts[index + 1] += 1;
        }
        let header = &mut halves[HEADER * f..HEADER * (f + 1)];
        for (entry, value) in header.iter_mut().zip(lattice) {
            *entry = (value as f32).to_bits();
        }
        if periodic {
            magnitude = image_magnitude(&lattice, &shape.reach);
        }
        header[9] = scan_radius2(rcut, magnitude).to_bits();
        for axis in 0..3 {
            header[10 + axis] = grid[axis] as u32;
            header[13 + axis] = shape.reach[axis] as u32;
        }
        header[16] = u32::from(periodic);
        header[17] = before as u32;
        // Packed images need |q| < 512; past that the centers go serial.
        header[18] = u32::from(shape.reach.iter().all(|&r| r < 500));
        header[19] = 0;
        // Counting sort of the system's atoms by cell. The first entry of
        // each cell is a place in the list of all atoms in cell order.
        for k in 0..count {
            counts[k + 1] += counts[k];
        }
        let base = first[f];
        for (entry, &k) in halves[at_starts + before..at_starts + before + count]
            .iter_mut()
            .zip(&counts[..count])
        {
            *entry = (base + k) as u32;
        }
        for (&index, &atom) in flat.iter().zip(mine) {
            let index = index as usize;
            let k = base + counts[index];
            counts[index] += 1;
            let atom = atom as usize;
            for axis in 0..3 {
                let position = f64::from_bits(doubles[at_positions + 3 * atom + axis]);
                halves[at_floats + 3 * k + axis] = (position as f32).to_bits();
            }
            halves[at_atoms + k] = atom as u32;
            halves[at_system + atom] = f as u32;
        }
        before += count;
    }
    halves[at_starts + total] = natoms as u32;
    // The half of the last word past the entries, when there is one.
    if let Some(pad) = halves.get_mut(at_starts + total + 1) {
        *pad = 0;
    }
}

/// What the host works out for the packing on the device of `atoms` atoms
/// of one periodic system: the grid, the header as `fill` writes it for a
/// periodic system that comes first, and the matrices `pack_place` takes.
fn plan_on_device(lattice: &[[f64; 3]; 3], rcut: f64, atoms: usize) -> Result<DevicePlan> {
    let shape = Shape::periodic(lattice, rcut, atoms)?;
    let Place::Periodic { inverse, .. } = &shape.place else {
        return Err(Error("a periodic grid without its inverse lattice".into()));
    };
    let mut flat = [0.0; 9];
    let mut flat_inverse = [0.0; 9];
    for a in 0..3 {
        for b in 0..3 {
            flat[3 * a + b] = lattice[a][b];
            flat_inverse[3 * a + b] = inverse[a][b];
        }
    }
    let mut header = [0u32; HEADER];
    for (entry, value) in header.iter_mut().zip(flat) {
        *entry = (value as f32).to_bits();
    }
    header[9] = scan_radius2(rcut, image_magnitude(&flat, &shape.reach)).to_bits();
    for axis in 0..3 {
        header[10 + axis] = shape.cells[axis] as u32;
        header[13 + axis] = shape.reach[axis] as u32;
    }
    header[16] = 1;
    // Packed images need |q| < 512; past that the centers go serial.
    header[18] = u32::from(shape.reach.iter().all(|&r| r < 500));
    let total: usize = shape.cells.iter().product();
    check_cells(atoms, total)?;
    Ok(DevicePlan {
        lattice: flat,
        inverse: flat_inverse,
        grid: shape.cells.map(|cells| cells as i32),
        header,
        total,
        length: packed_words(atoms, total, 1),
    })
}

/// Square of the radius of the kernel's single-precision scan: the cutoff
/// plus what that arithmetic can misplace a distance by, so the scan keeps
/// every neighbor (and a few atoms just outside, which the pass in double
/// precision drops).
///
/// With coordinates and image shifts of magnitude at most `m`
/// (`magnitude`), rounding positions and lattice to single precision and
/// the sums that form a separation move each of its components by less
/// than 14 units of roundoff of `m` (7 epsilon), the distance by less than
/// 13 epsilon `m`, and the squared sum adds under one epsilon of the
/// cutoff. 32 epsilon of `m + rcut` leaves more than a factor two.
fn scan_radius2(rcut: f64, magnitude: f64) -> f32 {
    let wide = rcut + 32.0 * f64::from(f32::EPSILON) * (magnitude + rcut);
    let square = (wide * wide) as f32;
    // One step up, so rounding the square cannot shrink it.
    if square.is_finite() {
        f32::from_bits(square.to_bits() + 1)
    } else {
        f32::INFINITY
    }
}

/// `m` of `scan_radius2` for a periodic system: the largest coordinate of
/// an image shift its stencil reaches (positions wrapped into the cell are
/// smaller). An open system's is its largest coordinate.
fn image_magnitude(lattice: &[f64; 9], reach: &[usize; 3]) -> f64 {
    (0..3)
        .map(|a| {
            (0..3)
                .map(|b| (reach[b] + 1) as f64 * lattice[3 * b + a].abs())
                .sum::<f64>()
        })
        .fold(0.0, f64::max)
}

fn inverse(m: &[[f64; 3]; 3]) -> Result<[[f64; 3]; 3]> {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let inv = [
        [
            m[1][1] * m[2][2] - m[1][2] * m[2][1],
            m[0][2] * m[2][1] - m[0][1] * m[2][2],
            m[0][1] * m[1][2] - m[0][2] * m[1][1],
        ],
        [
            m[1][2] * m[2][0] - m[1][0] * m[2][2],
            m[0][0] * m[2][2] - m[0][2] * m[2][0],
            m[0][2] * m[1][0] - m[0][0] * m[1][2],
        ],
        [
            m[1][0] * m[2][1] - m[1][1] * m[2][0],
            m[0][1] * m[2][0] - m[0][0] * m[2][1],
            m[0][0] * m[1][1] - m[0][1] * m[1][0],
        ],
    ]
    .map(|row| row.map(|v| v / det));
    if !det.is_finite() || det.abs() < 1e-12 || inv.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Error("cell is singular or nonfinite".into()));
    }
    Ok(inv)
}

/// Grid size per axis (cells at least `rcut` wide, at most 512 per axis) and
/// the stencil half-width that reaches every neighbor within `rcut`.
fn grid_axis(width: f64, rcut: f64) -> (usize, usize) {
    let cells = ((width / rcut).floor() as usize).clamp(1, 512);
    (cells, stencil_reach(width, rcut, cells))
}

/// Cells to look at on each side so that everything within `rcut` is seen,
/// on an axis of `width` cut into `cells`.
fn stencil_reach(width: f64, rcut: f64, cells: usize) -> usize {
    ((rcut * cells as f64 / width * (1.0 + 1e-12)).ceil() as usize).max(1)
}

/// The most cells a grid for `atoms` atoms may have.
fn cell_limit(atoms: usize) -> usize {
    (4 * atoms).max(64)
}

/// The most cells the grids of `systems` systems with `atoms` atoms between
/// them may have: `cell_limit` of each.
fn cells_bound(atoms: usize, systems: usize) -> usize {
    4 * atoms + 64 * systems
}

/// Words of the packed kernel input for `atoms` atoms in `systems` systems
/// whose grids have `cells` cells in all: doubles, then four-byte entries
/// two to a word.
fn packed_words(atoms: usize, cells: usize, systems: usize) -> usize {
    let doubles = 9 * systems + 3 * atoms;
    let halves = HEADER * systems + 8 * atoms + cells + 1;
    doubles + halves.div_ceil(2)
}

/// Fewer, wider cells when the grid of `grid_axis` has many more cells than
/// there are atoms (a molecule in a large box): at most `cell_limit`. Empty
/// cells cost host time and upload size for nothing, and the limit bounds
/// the size of the kernel input.
fn coarsen(
    cells: &mut [usize; 3],
    reach: &mut [usize; 3],
    widths: &[f64; 3],
    rcut: f64,
    atoms: usize,
) {
    let limit = cell_limit(atoms);
    loop {
        let total: usize = cells.iter().product();
        // Axes that still have cells to give up share the reduction.
        let divisible = cells.iter().filter(|&&c| c > 1).count();
        if total <= limit || divisible == 0 {
            break;
        }
        let shrink = (limit as f64 / total as f64).powf(1.0 / divisible as f64);
        for count in cells.iter_mut().filter(|c| **c > 1) {
            *count = ((*count as f64 * shrink) as usize).max(1);
        }
    }
    for axis in 0..3 {
        reach[axis] = stencil_reach(widths[axis], rcut, cells[axis]);
    }
}

/// The grid of one system: cells per axis, how far the stencil reaches, and
/// where an atom goes.
struct Shape {
    cells: [usize; 3],
    reach: [usize; 3],
    place: Place,
}

enum Place {
    /// Fractional coordinates by the inverse lattice, wrapped into the cell.
    Periodic {
        inverse: [[f64; 3]; 3],
        lattice: [[f64; 3]; 3],
    },
    /// Coordinates in the box around the atoms, `width` at least the cutoff.
    Open { lo: [f64; 3], width: [f64; 3] },
}

impl Shape {
    /// The grid of `atoms` atoms in a periodic cell. It follows from the
    /// lattice, the cutoff and that number alone, so the host has it without
    /// reading a position.
    fn periodic(lattice: &[[f64; 3]; 3], rcut: f64, atoms: usize) -> Result<Self> {
        let mut cells = [1; 3];
        let mut reach = [1; 3];
        let mut widths = [0.0; 3];
        let inverse = inverse(lattice)?;
        for axis in 0..3 {
            // Distance between lattice planes = 1 / |reciprocal vector|.
            let norm = (0..3).map(|a| inverse[a][axis].powi(2)).sum::<f64>().sqrt();
            widths[axis] = 1.0 / norm;
            (cells[axis], reach[axis]) = grid_axis(widths[axis], rcut);
        }
        coarsen(&mut cells, &mut reach, &widths, rcut, atoms);
        Ok(Self {
            cells,
            reach,
            place: Place::Periodic {
                inverse,
                lattice: *lattice,
            },
        })
    }

    /// The grid of the atoms `mine` of `positions` in `cell`.
    fn new(positions: &[[f64; 3]], mine: &[u32], cell: &Cell, rcut: f64) -> Result<Self> {
        let mut cells = [1; 3];
        let mut reach = [1; 3];
        let mut widths = [0.0; 3];
        let place = match cell {
            Cell::Periodic(lattice) => return Self::periodic(lattice, rcut, mine.len()),
            Cell::Open => {
                let lo: [f64; 3] = std::array::from_fn(|a| {
                    mine.iter()
                        .map(|&atom| positions[atom as usize][a])
                        .fold(f64::INFINITY, f64::min)
                });
                let hi: [f64; 3] = std::array::from_fn(|a| {
                    mine.iter()
                        .map(|&atom| positions[atom as usize][a])
                        .fold(f64::NEG_INFINITY, f64::max)
                });
                for axis in 0..3 {
                    widths[axis] = (hi[axis] - lo[axis]).max(rcut);
                    (cells[axis], reach[axis]) = grid_axis(widths[axis], rcut);
                }
                Place::Open { lo, width: widths }
            }
        };
        coarsen(&mut cells, &mut reach, &widths, rcut, mine.len());
        Ok(Self {
            cells,
            reach,
            place,
        })
    }

    /// The cell of an atom at `p`, and its position: wrapped into the cell
    /// when the system is periodic, as it is when open.
    #[inline(always)]
    fn place(&self, p: &[f64; 3]) -> ([usize; 3], [f64; 3]) {
        let (fraction, position): ([f64; 3], [f64; 3]) = match &self.place {
            Place::Periodic { inverse, lattice } => {
                let mut f: [f64; 3] =
                    std::array::from_fn(|b| (0..3).map(|a| p[a] * inverse[a][b]).sum());
                for v in &mut f {
                    *v -= v.floor();
                    if *v >= 1.0 {
                        *v = 0.0;
                    }
                }
                let wrapped = std::array::from_fn(|a| (0..3).map(|b| f[b] * lattice[b][a]).sum());
                (f, wrapped)
            }
            Place::Open { lo, width } => (
                std::array::from_fn(|a| ((p[a] - lo[a]) / width[a]).min(1.0 - f64::EPSILON)),
                *p,
            ),
        };
        let cell = std::array::from_fn(|a| {
            ((fraction[a] * self.cells[a] as f64) as usize).min(self.cells[a] - 1)
        });
        (cell, position)
    }
}

/// Shared memory one block may use without opting in to more.
const SHARED_LIMIT: usize = 48 * 1024;

/// Doubles of shared memory of a block of `warps` warps for a buffer of
/// `capacity` neighbors.
fn block_doubles(capacity: usize, ntypes: usize, warps: usize) -> usize {
    capacity + warps + (3 * capacity + ntypes + 2) / 2
}

/// The largest buffer whose block fits [`SHARED_LIMIT`].
fn max_capacity(ntypes: usize, warps: usize) -> usize {
    (2 * (SHARED_LIMIT / 8) - 2 * warps - ntypes - 2) / 5
}

/// Warps that work on one center by default. Timed on an RTX 4090 with one,
/// two, four and eight, in evaluations of the HAP model (float32 with
/// tables; 88 to 5,632 atoms) and of a water model (float64; 192 and 1,536):
/// four were the fastest or within the scatter of the fastest throughout.
/// Two kept up only for thousands of atoms; eight were within the scatter
/// of four up to 224 atoms, slower from 704 on, and cost the kernel a third
/// more time for 5,632. Against one warp, an evaluation of 88 to 704 atoms
/// is 2 to 7 microseconds shorter. One of 12,288 water atoms (of 60,000) was
/// longer in three runs, by 26 to 164, which the scatter of the runs (41 to
/// 138) leaves unsettled (`bench/results/SUMMARY.md`).
const WARPS_PER_CENTER: usize = 4;

/// Most warps per center. Within a multiprocessor's 65,536 registers up to
/// 128 a thread (the kernel takes 80).
const MAX_WARPS_PER_CENTER: usize = 16;

/// The most atoms one search (and one pass of an evaluation) takes: the
/// kernels address the three coordinates of an atom with 32-bit ints
/// (`3 * i + axis`), so `3 * MAX_ATOMS` must fit in an `i32`.
pub const MAX_ATOMS: usize = i32::MAX as usize / 3;

/// Whether a search of `natoms` atoms fits the kernels' 32-bit indices.
fn check_atoms(natoms: usize) -> Result<()> {
    if natoms == 0 || natoms > MAX_ATOMS {
        return Err(Error(format!(
            "neighbor search needs 1..={MAX_ATOMS} atoms; got {natoms}"
        )));
    }
    Ok(())
}

/// Whether the cell grids of a search fit the kernels' 32-bit indices: the
/// kernels take the cells of all grids, and the cells of the systems before
/// each, as ints, and index one entry past a grid's last cell. Counting the
/// atoms in as well makes the bound conservative, by at most `natoms`.
fn check_cells(natoms: usize, cells: usize) -> Result<()> {
    if natoms
        .checked_add(cells)
        .and_then(|n| n.checked_add(1))
        .is_none_or(|n| i32::try_from(n).is_err())
    {
        return Err(Error(format!(
            "neighbor search over {natoms} atoms in {cells} cells exceeds the kernels' 32-bit indices"
        )));
    }
    Ok(())
}

/// The fewest atoms of one periodic system whose search input the device
/// packs by default (see [`NeighborSearch::device_pack_atoms`]).
pub const DEVICE_PACK_ATOMS: usize = 3072;

/// The environment variable that sets another default for the searches a
/// process makes.
const DEVICE_PACK_VARIABLE: &str = "OMNIMD_DEVICE_PACK_ATOMS";

/// The default of a search's threshold from what `DEVICE_PACK_VARIABLE`
/// holds: its whole number of atoms, [`DEVICE_PACK_ATOMS`] when it is not
/// set, and an error for anything else.
fn default_pack_atoms(variable: std::result::Result<String, std::env::VarError>) -> Result<usize> {
    match variable {
        Ok(text) => text.trim().parse::<usize>().map_err(|_| {
            Error(format!(
                "{DEVICE_PACK_VARIABLE} must be a whole number of atoms, got {text:?}"
            ))
        }),
        Err(std::env::VarError::NotPresent) => Ok(DEVICE_PACK_ATOMS),
        Err(std::env::VarError::NotUnicode(_)) => Err(Error(format!(
            "{DEVICE_PACK_VARIABLE} must be a whole number of atoms"
        ))),
    }
}

impl NeighborSearch {
    pub fn new(rcut: f64, sel: &[usize]) -> Result<Self> {
        if !(rcut.is_finite() && rcut > 0.0) {
            return Err(Error(format!(
                "rcut must be finite and positive, got {rcut}"
            )));
        }
        let slots: usize = sel.iter().sum();
        if slots == 0 || slots > 65536 {
            return Err(Error(format!("sum(sel) must be in 1..=65536, got {slots}")));
        }
        // A process may set its own default, so that code which never names
        // a threshold (the suites) can run with the packing on the device.
        let default_pack_atoms = default_pack_atoms(std::env::var(DEVICE_PACK_VARIABLE))?;
        Ok(Self {
            rcut,
            sel: sel.to_vec(),
            slots,
            words: Vec::new(),
            scratch: Scratch::default(),
            warps: WARPS_PER_CENTER,
            device_pack_atoms: None,
            default_pack_atoms,
            searches: 0,
            device_packs: 0,
            #[cfg(test)]
            reverse_runs: false,
            state: None,
        })
    }

    /// The fewest atoms of a search of one periodic system, named by no list
    /// of systems, whose input the device packs (`PACK_SOURCE`), when a
    /// number was set: the host packs the input of fewer atoms, of an open
    /// cell and of several systems, and uploads it. `None` is how a search
    /// starts: [`DEVICE_PACK_ATOMS`], or what the environment variable
    /// `OMNIMD_DEVICE_PACK_ATOMS` held when the search was made. The list is
    /// the same to the last bit either way.
    pub fn device_pack_atoms(&self) -> Option<usize> {
        self.device_pack_atoms
    }

    /// Override [`Self::device_pack_atoms`]; `Some(0)` has the device pack
    /// every search of one periodic system named by no list,
    /// `Some(usize::MAX)` none, and `None` restores the default.
    pub fn set_device_pack_atoms(&mut self, atoms: Option<usize>) {
        self.device_pack_atoms = atoms;
    }

    /// Searches launched so far.
    pub fn searches(&self) -> usize {
        self.searches
    }

    /// The searches among [`Self::searches`] whose input the device packed
    /// (see [`Self::device_pack_atoms`]).
    pub fn device_packs(&self) -> usize {
        self.device_packs
    }

    /// The warps that work on one center, 1 to `MAX_WARPS_PER_CENTER` (16).
    /// Every count gives the same list. For tests and probes.
    #[doc(hidden)]
    pub fn set_warps_per_center(&mut self, warps: usize) {
        self.warps = warps.clamp(1, MAX_WARPS_PER_CENTER);
    }

    /// Neighbors of every atom. The list is overwritten by the next search.
    pub fn run(
        &mut self,
        device: &Device,
        positions: &[[f64; 3]],
        types: &[i32],
        cell: &Cell,
    ) -> Result<&NeighborList> {
        let mirror = None::<&mut CudaSlice<i32>>;
        let cells = std::slice::from_ref(cell);
        self.search(device, positions, types, &[], cells, None, mirror)
    }

    /// `run` that also writes the status bits of each center to `mirror`
    /// (`[natoms]`), for a caller that fetches them along with its own
    /// results and folds them with [`NeighborList::status`].
    pub fn run_mirrored(
        &mut self,
        device: &Device,
        positions: &[[f64; 3]],
        types: &[i32],
        cell: &Cell,
        mirror: &mut impl DevicePtrMut<i32>,
    ) -> Result<&NeighborList> {
        let cells = std::slice::from_ref(cell);
        self.search(device, positions, types, &[], cells, None, Some(mirror))
    }

    /// `run` for several systems that do not see each other, such as the
    /// frames of a batch, in one launch: atom `i` belongs to system
    /// `system[i]`, whose cell is `cells[system[i]]`, and gets the neighbors
    /// it would get if its system were searched alone. Neighbor indices are
    /// positions in `positions`, the one list of all atoms, which may be in
    /// any order; atoms of one system rank among themselves by that order.
    /// Every system needs an atom. `system` may be left empty when there is
    /// one system.
    pub fn run_systems(
        &mut self,
        device: &Device,
        positions: &[[f64; 3]],
        types: &[i32],
        system: &[i32],
        cells: &[Cell],
    ) -> Result<&NeighborList> {
        let mirror = None::<&mut CudaSlice<i32>>;
        self.search(device, positions, types, system, cells, None, mirror)
    }

    /// [`Self::run_systems`] with the status mirror of
    /// [`Self::run_mirrored`].
    pub fn run_systems_mirrored(
        &mut self,
        device: &Device,
        positions: &[[f64; 3]],
        types: &[i32],
        system: &[i32],
        cells: &[Cell],
        mirror: &mut impl DevicePtrMut<i32>,
    ) -> Result<&NeighborList> {
        self.search(device, positions, types, system, cells, None, Some(mirror))
    }

    /// `run` with an explicit per-center shared buffer size; centers with
    /// more neighbors take the serial path. For tests of that path.
    #[doc(hidden)]
    pub fn run_with_capacity(
        &mut self,
        device: &Device,
        positions: &[[f64; 3]],
        types: &[i32],
        cell: &Cell,
        capacity: Option<usize>,
    ) -> Result<&NeighborList> {
        let mirror = None::<&mut CudaSlice<i32>>;
        let cells = std::slice::from_ref(cell);
        self.search(device, positions, types, &[], cells, capacity, mirror)
    }

    /// [`Self::run_systems`] with the buffer size of
    /// [`Self::run_with_capacity`].
    #[doc(hidden)]
    pub fn run_systems_with_capacity(
        &mut self,
        device: &Device,
        positions: &[[f64; 3]],
        types: &[i32],
        system: &[i32],
        cells: &[Cell],
        capacity: Option<usize>,
    ) -> Result<&NeighborList> {
        let mirror = None::<&mut CudaSlice<i32>>;
        self.search(device, positions, types, system, cells, capacity, mirror)
    }

    /// The list of the last search.
    pub fn list(&self) -> Option<&NeighborList> {
        self.state.as_ref().map(|state| &state.list)
    }

    /// Gives the list of the last search away.
    pub fn into_list(self) -> Option<NeighborList> {
        self.state.map(|state| state.list)
    }

    #[allow(clippy::too_many_arguments)]
    fn search<M: DevicePtrMut<i32>>(
        &mut self,
        device: &Device,
        positions: &[[f64; 3]],
        types: &[i32],
        system: &[i32],
        cells: &[Cell],
        capacity: Option<usize>,
        mut mirror: Option<&mut M>,
    ) -> Result<&NeighborList> {
        let natoms = positions.len();
        let ntypes = self.sel.len();
        let systems = cells.len();
        let (rcut, slots) = (self.rcut, self.slots);
        check_atoms(natoms)?;
        if types.len() != natoms {
            return Err(Error(format!(
                "neighbor search needs one type for each atom; got {natoms} positions and {} types",
                types.len()
            )));
        }
        if ntypes == 0 || types.iter().any(|&t| t < 0 || t as usize >= ntypes) {
            return Err(Error(format!("atom types must be in 0..{ntypes}")));
        }
        if positions.iter().flatten().any(|v| !v.is_finite()) {
            return Err(Error("nonfinite atom position".into()));
        }
        // One system needs no list of who belongs to it.
        let named = !(system.is_empty() && systems == 1);
        if systems == 0
            || systems > natoms
            || (named && system.len() != natoms)
            || system.iter().any(|&s| s < 0 || s as usize >= systems)
        {
            return Err(Error(format!(
                "neighbor search over {systems} systems needs one system below that for each of the {natoms} atoms; got {}",
                system.len()
            )));
        }
        if mirror.as_ref().is_some_and(|m| m.len() != natoms) {
            return Err(Error(format!(
                "the status mirror needs one entry for each of the {natoms} atoms"
            )));
        }
        // One periodic system of enough atoms, named by no list: the device
        // packs its input. Everything else is packed here.
        let threshold = self.device_pack_atoms.unwrap_or(self.default_pack_atoms);
        let on_device = match cells {
            [Cell::Periodic(lattice)] if !named && natoms >= threshold => {
                Some(plan_on_device(lattice, rcut, natoms)?)
            }
            _ => None,
        };
        let length = match &on_device {
            Some(plan) => plan.length,
            None => {
                let _total = pack(
                    &mut self.words,
                    &mut self.scratch,
                    positions,
                    system,
                    cells,
                    rcut,
                )?;
                #[cfg(test)]
                if self.reverse_runs {
                    tests::reverse_runs(&mut self.words, natoms, systems, _total);
                }
                self.words.len()
            }
        };

        let stream = device.stream();
        let reusable = self.state.as_ref().is_some_and(|s| {
            Arc::ptr_eq(&s.stream, stream) && s.list.natoms == natoms && s.systems == systems
        });
        if !reusable {
            // Frees the old buffers before the new ones are allocated.
            self.state = None;
            self.state = Some(State::new(device, &self.sel, slots, types, systems)?);
        }
        let Some(state) = self.state.as_mut() else {
            return Err(Error("neighbor search lost its device state".into()));
        };
        if state.types != types {
            stream
                .memcpy_htod(types, &mut state.list.types)
                .map_err(cuda_error("host-to-device copy"))?;
            state.types = types.to_vec();
        }
        if state.packed.len() < length {
            return Err(Error(format!(
                "neighbor search input of {length} words exceeds its bound of {}",
                state.packed.len()
            )));
        }
        match &on_device {
            Some(plan) => state.pack_on_device(device, positions, plan)?,
            None => stream
                .memcpy_htod(&self.words, &mut state.packed)
                .map_err(cuda_error("host-to-device copy"))?,
        }

        let scalars = [natoms as i32, ntypes as i32, systems as i32];
        let slots_i = slots as i32;
        // One center per block, of `self.warps` warps: blocks spread over the
        // multiprocessors, each with its own few double precision units.
        // (Measured with a warp per center: 4 centers per block cost 15% more
        // time for 88 atoms and the same for thousands.)
        let warps = self.warps;
        let capacity = capacity
            .unwrap_or(slots + slots / 2 + 32)
            .min(max_capacity(ntypes, warps));
        let block_bytes = block_doubles(capacity, ntypes, warps) * 8;
        let capacity_i = capacity as i32;
        {
            let list = &mut state.list;
            let inputs = [
                state.packed.device_ptr(stream),
                list.types.device_ptr(stream),
                state.tables.device_ptr(stream),
            ];
            let outputs = [
                list.index.device_ptr_mut(stream),
                list.delta.device_ptr_mut(stream),
                list.dist.device_ptr_mut(stream),
                list.count.device_ptr_mut(stream),
                list.min_distance.device_ptr_mut(stream),
                list.flags.device_ptr_mut(stream),
            ];
            // A null pointer when the caller wants no copy of the status.
            let mirror = mirror.as_mut().map(|m| m.device_ptr_mut(stream));
            let mirror_pointer = mirror.as_ref().map_or(0, |(pointer, _)| *pointer);
            let mut launch = stream.launch_builder(&state.function);
            for (p, _) in &inputs {
                launch.arg(p);
            }
            for s in &scalars {
                launch.arg(s);
            }
            launch.arg(&rcut);
            launch.arg(&slots_i);
            launch.arg(&capacity_i);
            for (p, _) in &outputs {
                launch.arg(p);
            }
            launch.arg(&mirror_pointer);
            let config = LaunchConfig {
                grid_dim: (natoms as u32, 1, 1),
                block_dim: (32 * warps as u32, 1, 1),
                shared_mem_bytes: block_bytes as u32,
            };
            unsafe { launch.launch(config) }
                .map(drop)
                .map_err(cuda_error("neighbor search launch"))?;
        }
        self.searches += 1;
        self.device_packs += usize::from(on_device.is_some());
        Ok(&state.list)
    }
}

impl NeighborList {
    pub fn build(
        device: &Device,
        positions: &[[f64; 3]],
        types: &[i32],
        cell: &Cell,
        rcut: f64,
        sel: &[usize],
    ) -> Result<Self> {
        Self::build_with_capacity(device, positions, types, cell, rcut, sel, None)
    }

    /// `build` with an explicit per-center shared buffer size; centers with
    /// more neighbors take the serial path. For tests of that path.
    #[doc(hidden)]
    pub fn build_with_capacity(
        device: &Device,
        positions: &[[f64; 3]],
        types: &[i32],
        cell: &Cell,
        rcut: f64,
        sel: &[usize],
        capacity: Option<usize>,
    ) -> Result<Self> {
        let mut search = NeighborSearch::new(rcut, sel)?;
        search.run_with_capacity(device, positions, types, cell, capacity)?;
        search
            .into_list()
            .ok_or_else(|| Error("neighbor search kept no list".into()))
    }

    /// Reads status bits; the OR over all centers says the same as each on
    /// its own. Errors on coincident atoms; otherwise returns whether some
    /// center had more neighbors of a type than `sel` (the farthest were
    /// dropped).
    pub fn status(bits: i32) -> Result<bool> {
        if bits & COINCIDENT != 0 {
            return Err(Error(
                "coincident or near-coincident atoms (distance <= 1e-12 angstrom)".into(),
            ));
        }
        Ok(bits & TRUNCATED != 0)
    }

    /// Waits for the search and reads its status with [`Self::status`].
    pub fn check(&self, device: &Device) -> Result<bool> {
        let flags = device.download(&self.flags)?;
        Self::status(flags.iter().fold(0, |all, flag| all | flag))
    }

    pub fn stats(&self, device: &Device) -> Result<NeighborStats> {
        let ntypes = self.sel.len();
        let counts = device.download(&self.count)?;
        let max_count = (0..ntypes)
            .map(|t| {
                counts
                    .iter()
                    .skip(t)
                    .step_by(ntypes)
                    .map(|&c| c as usize)
                    .max()
                    .unwrap_or(0)
            })
            .collect();
        let min_distance = device
            .download(&self.min_distance)?
            .into_iter()
            .fold(f64::INFINITY, f64::min);
        Ok(NeighborStats {
            max_count,
            min_distance,
        })
    }

    /// Same as `check`.
    pub fn truncated(&self, device: &Device) -> Result<bool> {
        self.check(device)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atoms_and_cells_stay_within_32_bit_indices() {
        assert_eq!(MAX_ATOMS, 715_827_882);
        assert!(3 * MAX_ATOMS <= i32::MAX as usize && 3 * (MAX_ATOMS + 1) > i32::MAX as usize);
        assert!(check_atoms(1).is_ok());
        assert!(check_atoms(MAX_ATOMS).is_ok());
        assert!(check_atoms(0).is_err());
        assert!(check_atoms(MAX_ATOMS + 1).is_err());
        let max = i32::MAX as usize;
        assert!(check_cells(1, max - 2).is_ok());
        assert!(check_cells(1, max - 1).is_err());
        assert!(check_cells(MAX_ATOMS, max - 1 - MAX_ATOMS).is_ok());
        assert!(check_cells(MAX_ATOMS, max - MAX_ATOMS).is_err());
        assert!(check_cells(usize::MAX, 1).is_err());
    }

    #[test]
    fn stencil_reaches_cutoff_on_small_and_large_axes() {
        // 12.43 Å box, 6 Å cutoff: 2 cells, one neighbor cell each way.
        assert_eq!(grid_axis(12.43, 6.0), (2, 1));
        // Box narrower than the cutoff: one cell, stencil over two images.
        assert_eq!(grid_axis(4.0, 6.0), (1, 2));
        assert_eq!(grid_axis(49.7, 6.0), (8, 1));
        assert_eq!(grid_axis(1e6, 1.0).0, 512);
    }

    #[test]
    fn a_sparse_box_gets_few_cells() {
        // Three atoms in a 400 Å box: 80 cells per axis by the cutoff alone.
        let cell = Cell::Periodic([[400.0, 0.0, 0.0], [0.0, 400.0, 0.0], [0.0, 0.0, 400.0]]);
        let atoms = [[1.0, 2.0, 3.0], [399.0, 200.0, 5.0], [150.0, 150.0, 150.0]];
        let grid = Shape::new(&atoms, &[0, 1, 2], &cell, 5.0).unwrap();
        let total: usize = grid.cells.iter().product();
        assert!((27..=64).contains(&total), "{:?}", grid.cells);
        assert!(grid.cells.iter().all(|&c| c == grid.cells[0]));
        assert_eq!(grid.reach, [1, 1, 1]);
        // The packed input of any grid fits the bound it is allocated by.
        let (mut words, mut scratch) = (Vec::new(), Scratch::default());
        let packed = pack(&mut words, &mut scratch, &atoms, &[], &[cell], 5.0).unwrap();
        assert_eq!(packed, total);
        assert_eq!(words.len(), packed_words(3, total, 1));
        assert!(words.len() <= packed_words(3, cells_bound(3, 1), 1));
        assert!(cell_limit(3) <= cells_bound(3, 1));
        // A dense box keeps cells of the cutoff.
        let dense: Vec<[f64; 3]> = (0..4000)
            .map(|i| {
                [
                    i as f64 % 20.0,
                    (i / 20) as f64 % 20.0,
                    (i / 400) as f64 * 2.0,
                ]
            })
            .collect();
        let cell = Cell::Periodic([[20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [0.0, 0.0, 20.0]]);
        let all: Vec<u32> = (0..4000).collect();
        assert_eq!(
            Shape::new(&dense, &all, &cell, 5.0).unwrap().cells,
            [4, 4, 4]
        );
        // Wider cells never shorten the stencil below what the cutoff needs.
        // An axis with one cell has none to give up; its stencil stays as
        // wide as the cutoff needs.
        let (mut cells, mut reach) = ([1, 80, 80], [3, 1, 1]);
        coarsen(&mut cells, &mut reach, &[2.0, 400.0, 400.0], 5.0, 3);
        assert!(cells[0] == 1 && cells[1] == cells[2] && (6..=8).contains(&cells[1]));
        assert_eq!(reach, [3, 1, 1]);
        // Two cells on an axis can only become one.
        let (mut cells, mut reach) = ([2, 2, 500], [1, 1, 1]);
        coarsen(&mut cells, &mut reach, &[12.0, 12.0, 3000.0], 5.0, 1);
        assert!(
            cells.iter().product::<usize>() <= 64 && cells[2] >= 16,
            "{cells:?}"
        );
    }

    #[test]
    fn systems_are_packed_side_by_side() {
        // A periodic box and an open pair, their atoms interleaved.
        let cells = [
            Cell::Periodic([[12.0, 0.0, 0.0], [0.0, 12.0, 0.0], [0.0, 0.0, 24.0]]),
            Cell::Open,
        ];
        let positions = [
            [1.0, 1.0, 1.0],
            [100.0, 0.0, 0.0],
            [7.0, 7.0, 13.0],
            [101.0, 0.0, 0.0],
            [1.0, 1.0, 47.0],
        ];
        let system = [0, 1, 0, 1, 0];
        let (mut words, mut scratch) = (Vec::new(), Scratch::default());
        let total = pack(&mut words, &mut scratch, &positions, &system, &cells, 6.0).unwrap();
        // 2 x 2 x 4 cells of the cutoff in the box, one around the pair.
        assert_eq!(total, 17);
        assert_eq!(words.len(), packed_words(5, total, 2));
        assert!(words.len() <= packed_words(5, cells_bound(5, 2), 2));
        let halves = entries(&words, 9 * 2 + 3 * 5);
        let header = |f: usize| &halves[HEADER * f..HEADER * (f + 1)];
        assert_eq!(header(0)[10..13], [2, 2, 4]);
        assert_eq!(f32::from_bits(header(0)[8]), 24.0);
        assert_eq!((header(0)[16], header(1)[16]), (1, 0));
        assert_eq!((header(0)[17], header(1)[17]), (0, 16));
        assert_eq!((header(0)[18], header(1)[18]), (1, 1));
        // The margin of each system follows its own coordinates.
        assert!(f32::from_bits(header(1)[9]) > f32::from_bits(header(0)[9]));
        // Atoms in cell order: those of the box, then the pair.
        let at_atoms = HEADER * 2 + 6 * 5;
        let mut boxed = halves[at_atoms..at_atoms + 3].to_vec();
        boxed.sort_unstable();
        assert_eq!(boxed, [0, 2, 4]);
        assert_eq!(halves[at_atoms + 3..at_atoms + 5], [1, 3]);
        assert_eq!(halves[at_atoms + 5..at_atoms + 10], [0, 1, 0, 1, 0]);
        // Cell starts run on from one system into the next.
        let start = &halves[at_atoms + 10..];
        assert_eq!(start.len(), total + 1);
        assert!(start.windows(2).all(|pair| pair[0] <= pair[1]));
        assert_eq!((start[0], start[16], start[17]), (0, 3, 5));
        // Positions stay at their atoms; those of the box are wrapped into it.
        let position = |atom: usize, axis: usize| f64::from_bits(words[18 + 3 * atom + axis]);
        assert_eq!(position(1, 0), 100.0);
        assert!((position(4, 2) - 23.0).abs() < 1e-12);
        assert_eq!(f64::from_bits(words[8]), 24.0);
        assert_eq!(f64::from_bits(words[9]), 0.0);
        // The float copy of an atom lies where the cell order puts it.
        let place = halves[at_atoms..at_atoms + 5]
            .iter()
            .position(|&a| a == 3)
            .unwrap();
        assert_eq!(f32::from_bits(halves[HEADER * 2 + 3 * place]), 101.0);
        // Every system needs an atom.
        assert!(pack(&mut words, &mut scratch, &positions, &[0; 5], &cells, 6.0).is_err());
    }

    #[test]
    fn the_scan_radius_covers_single_precision_rounding() {
        // The radius of the header of a system of one atom.
        let scan = |cell: Cell, atom: [f64; 3]| {
            let (mut words, mut scratch) = (Vec::new(), Scratch::default());
            pack(&mut words, &mut scratch, &[atom], &[], &[cell], 5.0).unwrap();
            f64::from(f32::from_bits(entries(&words, 9 + 3)[9])).sqrt()
        };
        let cell = Cell::Periodic([[400.0, 0.0, 0.0], [0.0, 30.0, 0.0], [0.0, 0.0, 30.0]]);
        let wide = scan(cell, [1.0, 1.0, 1.0]);
        // Coordinates and shifts reach 800 Å here: 32 epsilon of that.
        let margin = 32.0 * f64::from(f32::EPSILON) * (800.0 + 5.0);
        assert!(wide > 5.0 + margin && wide < 5.0 + 1.01 * margin, "{wide}");
        // In an open cell the coordinates themselves set the scale.
        let wide = scan(Cell::Open, [3.0e5, -1.0e5, 0.0]);
        assert!(wide > 5.0 + 1.1 && wide < 5.0 + 1.2, "{wide}");
        // Out of the range of floats, everything passes the scan.
        assert_eq!(scan_radius2(1e30, 3.0e5), f32::INFINITY);
    }

    #[test]
    fn the_largest_buffer_fits_the_shared_memory_of_a_block() {
        let fits =
            |capacity, ntypes, warps| block_doubles(capacity, ntypes, warps) * 8 <= SHARED_LIMIT;
        for warps in 1..=MAX_WARPS_PER_CENTER {
            for ntypes in 1..=40 {
                let capacity = max_capacity(ntypes, warps);
                assert!(
                    fits(capacity, ntypes, warps),
                    "{ntypes} types, {warps} warps"
                );
                // At most one neighbor short of the most that fit.
                assert!(
                    !fits(capacity + 2, ntypes, warps),
                    "{ntypes} types, {warps} warps"
                );
            }
        }
        // The block holds what the default capacity asks for at the selection
        // of the HAP models.
        assert!(max_capacity(5, WARPS_PER_CENTER) >= 212 + 212 / 2 + 32);
    }

    #[test]
    fn periodic_binning_wraps_into_the_cell() {
        let cell = Cell::Periodic([[10.0, 0.0, 0.0], [2.0, 10.0, 0.0], [0.0, 0.0, 10.0]]);
        let atoms = [[-1.0, 5.0, 25.0], [9.999, 0.0, 0.0]];
        let grid = Shape::new(&atoms, &[0, 1], &cell, 3.0).unwrap();
        let placed = atoms.map(|p| grid.place(&p));
        for (c, p) in &placed {
            assert!(c.iter().zip(&grid.cells).all(|(&c, &n)| c < n));
            assert!(p.iter().all(|v| v.is_finite()));
        }
        assert!((placed[0].1[2] - 5.0).abs() < 1e-12);
        assert!(inverse(&[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]]).is_err());
    }

    /// The four-byte entries of a packed input with `doubles` doubles, two
    /// to a word as they lie in memory.
    fn entries(words: &[u64], doubles: usize) -> Vec<u32> {
        words[doubles..]
            .iter()
            .flat_map(|word| {
                let bytes = word.to_ne_bytes();
                [0, 4].map(|at| u32::from_ne_bytes([0, 1, 2, 3].map(|b| bytes[at + b])))
            })
            .collect()
    }

    /// The four-byte entries of a packed input with `doubles` doubles, in
    /// place.
    fn entries_mut(words: &mut [u64], doubles: usize) -> &mut [u32] {
        let rest = &mut words[doubles..];
        // SAFETY: u32 has no invalid bit patterns and an alignment that
        // divides that of u64, and `rest` holds twice as many of them as it
        // holds words.
        unsafe { std::slice::from_raw_parts_mut(rest.as_mut_ptr().cast(), 2 * rest.len()) }
    }

    /// Reverses the run of every cell of a packed input of `systems` systems
    /// whose grids have `total` cells: the atoms of the run with their float
    /// positions. Every other word stays. The search must give the same list
    /// (`NeighborSearch::reverse_runs`).
    pub(super) fn reverse_runs(words: &mut [u64], natoms: usize, systems: usize, total: usize) {
        let halves = entries_mut(words, 9 * systems + 3 * natoms);
        let at_floats = HEADER * systems;
        let at_atoms = at_floats + 6 * natoms;
        let at_starts = at_atoms + 2 * natoms;
        for cell in 0..total {
            let first = halves[at_starts + cell] as usize;
            let end = halves[at_starts + cell + 1] as usize;
            halves[at_atoms + first..at_atoms + end].reverse();
            let (mut low, mut high) = (first, end);
            while low + 1 < high {
                high -= 1;
                for axis in 0..3 {
                    halves.swap(at_floats + 3 * low + axis, at_floats + 3 * high + axis);
                }
                low += 1;
            }
        }
    }

    /// Packs one case with the single pass, on both of its paths and over
    /// stale words and scratch, and with the packing it replaced: the same
    /// words, or the same error. The number of four-byte entries, if packed.
    fn pack_both(
        scratch: &mut Scratch,
        positions: &[[f64; 3]],
        system: &[i32],
        cells: &[Cell],
        rcut: f64,
    ) -> Option<usize> {
        let (mut expected, mut halves) = (Vec::new(), Vec::new());
        let old = reference::pack(&mut expected, &mut halves, positions, system, cells, rcut);
        let new = plan(scratch, positions, system, cells, rcut);
        let (total, length) = match (old, new) {
            (Ok(old), Ok((total, length))) => {
                assert_eq!((old, length), (total, expected.len()));
                (total, length)
            }
            (Err(old), Err(new)) => {
                assert_eq!(old, new);
                return None;
            }
            (old, new) => panic!("reference {old:?}, single pass {new:?}"),
        };
        let differs = |words: &[u64]| words.iter().zip(&expected).position(|(a, b)| a != b);
        let mut words = vec![u64::MAX; length];
        fill_any(&mut words, scratch, positions, cells, rcut, total);
        assert_eq!(differs(&words), None, "portable path, {} words", length);
        words.fill(0x5a5a_5a5a_5a5a_5a5a);
        fill(&mut words, scratch, positions, cells, rcut, total);
        assert_eq!(differs(&words), None, "dispatched path, {} words", length);
        words.fill(u64::MAX);
        assert_eq!(
            pack(&mut words, scratch, positions, system, cells, rcut),
            Ok(total)
        );
        assert_eq!(differs(&words), None, "pack, {} words", length);
        Some(halves.len())
    }

    #[test]
    fn the_single_pass_packs_the_words_of_the_reference() {
        let mut scratch = Scratch::default();
        let mut parities = [0; 2];
        let mut count = |entries: Option<usize>| {
            if let Some(entries) = entries {
                parities[entries % 2] += 1;
            }
        };
        let skewed = Cell::Periodic([[10.0, 0.0, 0.0], [3.0, 9.0, 0.0], [-2.0, 1.5, 11.0]]);
        // On faces and corners, outside the cell, signed zeros, subnormals.
        let edges = [
            [0.0, 0.0, 0.0],
            [-0.0, -0.0, -0.0],
            [1e-300, -1e-300, 5e-324],
            [-5e-324, 0.0, -1e-300],
            [10.0, 0.0, 0.0],
            [13.0, 9.0, 0.0],
            [11.0, 10.5, 11.0],
            [-25.0, 40.0, -33.0],
            [
                9.999_999_999_999_998,
                8.999_999_999_999_998,
                10.999_999_999_999_998,
            ],
            [5.0, 4.5, 5.5],
            [1e5, -3e4, 2e5],
        ];
        for n in 1..=edges.len() {
            count(pack_both(&mut scratch, &edges[..n], &[], &[skewed], 4.0));
            count(pack_both(
                &mut scratch,
                &edges[..n],
                &[],
                &[Cell::Open],
                4.0,
            ));
        }
        // An axis far thinner than the cutoff: a reach past the packed images.
        let thin = Cell::Periodic([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.01]]);
        count(pack_both(&mut scratch, &edges, &[], &[thin], 6.0));
        // A sparse box, coarsened; atoms that coincide in an open cell.
        let sparse = Cell::Periodic([[400.0, 0.0, 0.0], [0.0, 400.0, 0.0], [0.0, 0.0, 400.0]]);
        count(pack_both(&mut scratch, &edges, &[], &[sparse], 5.0));
        count(pack_both(
            &mut scratch,
            &[[1.0, 2.0, 3.0]; 4],
            &[],
            &[Cell::Open],
            5.0,
        ));
        // Three systems, their atoms interleaved.
        let small = Cell::Periodic([[4.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 30.0]]);
        let cells = [skewed, Cell::Open, small];
        let system: Vec<i32> = (0..edges.len() as i32).map(|i| i % 3).collect();
        count(pack_both(&mut scratch, &edges, &system, &cells, 4.0));
        // A system without atoms and a singular cell fail alike.
        assert_eq!(pack_both(&mut scratch, &edges, &[0; 11], &cells, 4.0), None);
        let flat = Cell::Periodic([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 1.0]]);
        assert_eq!(pack_both(&mut scratch, &edges, &[], &[flat], 4.0), None);
        // Random systems: skewed cells of 3 to 40 Å, open ones, atoms in and
        // around them at several scales.
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut uniform = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for _ in 0..400 {
            let systems = 1 + (uniform() * 3.0) as usize;
            let natoms = systems + (uniform() * 60.0) as usize;
            let scale = [1.0, 1.0, 10.0, 1e4][(uniform() * 4.0) as usize];
            let cells: Vec<Cell> = (0..systems)
                .map(|_| {
                    if uniform() < 0.25 {
                        return Cell::Open;
                    }
                    let length: [f64; 3] = std::array::from_fn(|_| 3.0 + 37.0 * uniform());
                    Cell::Periodic(std::array::from_fn(|a| {
                        std::array::from_fn(|b| {
                            if a == b {
                                length[a]
                            } else {
                                (uniform() - 0.5) * 0.6 * length[a]
                            }
                        })
                    }))
                })
                .collect();
            let positions: Vec<[f64; 3]> = (0..natoms)
                .map(|_| std::array::from_fn(|_| (uniform() * 50.0 - 15.0) * scale))
                .collect();
            // Every system gets an atom; the rest go anywhere.
            let system: Vec<i32> = (0..natoms)
                .map(|i| {
                    if i < systems {
                        i as i32
                    } else {
                        (uniform() * systems as f64) as i32
                    }
                })
                .collect();
            let rcut = 1.5 + 6.5 * uniform();
            count(pack_both(&mut scratch, &positions, &system, &cells, rcut));
        }
        // Inputs whose entries fill the last word and some that leave half.
        assert!(parities.iter().all(|&n| n > 20), "{parities:?}");
    }

    #[test]
    fn the_default_threshold_follows_the_variable() {
        use std::env::VarError;
        assert_eq!(
            default_pack_atoms(Err(VarError::NotPresent)),
            Ok(DEVICE_PACK_ATOMS)
        );
        assert_eq!(default_pack_atoms(Ok("0".into())), Ok(0));
        assert_eq!(default_pack_atoms(Ok(" 12288\n".into())), Ok(12288));
        assert_eq!(
            default_pack_atoms(Ok(usize::MAX.to_string())),
            Ok(usize::MAX)
        );
        for text in ["", "on", "-1", "1.5", "0x10", "12 288"] {
            assert!(default_pack_atoms(Ok(text.into())).is_err(), "{text:?}");
        }
        assert!(default_pack_atoms(Err(VarError::NotUnicode("atoms".into()))).is_err());
    }

    /// The packing on the device (`PACK_SOURCE`) held to `pack`: the words,
    /// the list and the counts (`checked_pack`). These tests open a device,
    /// under the rule of `OMNIMD_REQUIRE_GPU`. Every search of them sets its
    /// threshold, but for the one test that reads the environment variable.
    mod device_pack {
        use super::super::*;
        use super::entries;
        use std::array::from_fn;
        use std::sync::OnceLock;

        fn device() -> Option<&'static Device> {
            static DEVICE: OnceLock<Option<Device>> = OnceLock::new();
            DEVICE
                .get_or_init(|| match Device::new(0) {
                    Ok(device) => Some(device),
                    Err(error) if std::env::var_os("OMNIMD_REQUIRE_GPU").is_some() => {
                        panic!("OMNIMD_REQUIRE_GPU is set but no device: {error}")
                    }
                    Err(error) => {
                        eprintln!("skipping GPU tests: {error}");
                        None
                    }
                })
                .as_ref()
        }

        /// What fills the device's input before a pack. No entry and no
        /// double of an input holds it (asserted), and it is no NaN as a
        /// float or as a double, so a word left unwritten shows.
        const FILL_ENTRY: u32 = 0x5a5a_5a5a;
        const FILL_WORD: u64 = 0x5a5a_5a5a_5a5a_5a5a;

        /// Deterministic values in [0, 1), so that failures reproduce.
        struct Random(u64);

        impl Random {
            fn uniform(&mut self) -> f64 {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                (self.0 >> 11) as f64 / (1u64 << 53) as f64
            }
        }

        /// What a frame is named for, which `named_for` asserts from the
        /// host's side.
        #[derive(Clone, Copy, Debug, PartialEq)]
        enum Kind {
            Orthorhombic,
            Triclinic,
            Faces,
            Sparse,
            Crowded,
            /// More cells than `pack_starts` has threads: a multiple of them
            /// or not.
            ManyCells {
                multiple: bool,
            },
            NegativeColumn,
            Overflow,
            Thin,
        }

        struct Frame {
            name: &'static str,
            kind: Kind,
            lattice: [[f64; 3]; 3],
            positions: Vec<[f64; 3]>,
            types: Vec<i32>,
            rcut: f64,
            sel: [usize; 2],
        }

        fn diagonal(edges: [f64; 3]) -> [[f64; 3]; 3] {
            from_fn(|a| from_fn(|b| if a == b { edges[a] } else { 0.0 }))
        }

        /// The point at the fractional coordinates `s` of `lattice`.
        fn point(lattice: &[[f64; 3]; 3], s: &[f64; 3]) -> [f64; 3] {
            from_fn(|a| (0..3).map(|b| s[b] * lattice[b][a]).sum())
        }

        /// The fractional coordinates of `p` before the wrap, by the host's
        /// arithmetic (`Shape::place`).
        fn fraction(inverse: &[[f64; 3]; 3], p: &[f64; 3]) -> [f64; 3] {
            from_fn(|b| (0..3).map(|a| p[a] * inverse[a][b]).sum())
        }

        /// Two types, the second twice as frequent.
        fn types(natoms: usize, random: &mut Random) -> Vec<i32> {
            (0..natoms)
                .map(|_| i32::from(random.uniform() >= 1.0 / 3.0))
                .collect()
        }

        impl Frame {
            /// Atoms spread evenly at random over the cell.
            fn random(
                name: &'static str,
                kind: Kind,
                lattice: [[f64; 3]; 3],
                natoms: usize,
                rcut: f64,
                sel: [usize; 2],
                seed: u64,
            ) -> Self {
                let mut random = Random(seed);
                let positions = (0..natoms)
                    .map(|_| {
                        let s: [f64; 3] = from_fn(|_| random.uniform());
                        point(&lattice, &s)
                    })
                    .collect();
                let types = types(natoms, &mut random);
                Self {
                    name,
                    kind,
                    lattice,
                    positions,
                    types,
                    rcut,
                    sel,
                }
            }

            fn cell(&self) -> Cell {
                Cell::Periodic(self.lattice)
            }
        }

        /// (a): an orthorhombic box, the atoms spread evenly at random.
        fn orthorhombic(
            name: &'static str,
            natoms: usize,
            edges: [f64; 3],
            rcut: f64,
            sel: [usize; 2],
        ) -> Frame {
            let seed = 0xa000 + natoms as u64;
            Frame::random(
                name,
                Kind::Orthorhombic,
                diagonal(edges),
                natoms,
                rcut,
                sel,
                seed,
            )
        }

        /// (b): a lattice of nine nonzero entries, some negative, and every
        /// fourth atom up to ten box lengths outside the cell, on both sides.
        fn triclinic(name: &'static str, natoms: usize, rcut: f64, sel: [usize; 2]) -> Frame {
            let lattice = [[25.0, 1.5, -2.0], [-3.0, 31.0, 2.5], [1.0, -4.0, 37.5]];
            let mut frame = Frame::random(name, Kind::Triclinic, lattice, natoms, rcut, sel, 0xb);
            let mut random = Random(0xb0b);
            for position in frame.positions.iter_mut().step_by(4) {
                let shift: [f64; 3] = from_fn(|_| 20.0 * random.uniform() - 10.0);
                let by = point(&lattice, &shift);
                for axis in 0..3 {
                    position[axis] += by[axis];
                }
            }
            frame
        }

        /// (c): atoms on the faces of the grid's cells and at the origin,
        /// -0.0 among the coordinates, and atoms a hair below zero along each
        /// axis, which the wrap takes to 1.0 and from there to 0.0. The grid
        /// is 8 by 7 by 9 cells: the faces along the first axis are whole
        /// numbers whose fractions are exact, those of the others round.
        fn faces() -> Frame {
            let (edges, grid) = ([32.0, 30.0, 36.0], [8usize, 7, 9]);
            let face = |axis: usize, k: usize| edges[axis] * k as f64 / grid[axis] as f64;
            let mut random = Random(0xc);
            let mut positions = vec![[0.0; 3]];
            for axis in 0..3 {
                let on_faces = (0..=grid[axis]).map(|k| face(axis, k));
                for value in on_faces.chain([-0.0, -1e-30]) {
                    for _ in 0..5 {
                        let mut p: [f64; 3] = from_fn(|a| edges[a] * random.uniform());
                        p[axis] = value;
                        positions.push(p);
                    }
                }
            }
            // On the edges and the corners of cells: none twice, none at the
            // origin and none on a far face, which wraps onto the near one.
            for n in (5..8 * 7 * 9).step_by(11) {
                let k = [n / 63, (n / 9) % 7, n % 9];
                positions.push(from_fn(|a| face(a, k[a])));
            }
            let types = types(positions.len(), &mut random);
            Frame {
                name: "c: on the faces of cells",
                kind: Kind::Faces,
                lattice: diagonal(edges),
                positions,
                types,
                rcut: 3.99,
                sel: [8, 16],
            }
        }

        /// (d): few atoms in a large box, three to a site so that they have
        /// neighbors. `coarsen` cuts its grid, and most cells stay empty.
        fn sparse(
            name: &'static str,
            natoms: usize,
            edges: [f64; 3],
            rcut: f64,
            sel: [usize; 2],
        ) -> Frame {
            let mut random = Random(0xd);
            let mut positions = Vec::with_capacity(natoms);
            let mut site = [0.0; 3];
            for atom in 0..natoms {
                if atom % 3 == 0 {
                    site = from_fn(|a| edges[a] * random.uniform());
                }
                positions.push(from_fn(|a| site[a] + 3.0 * random.uniform() - 1.5));
            }
            let types = types(natoms, &mut random);
            Frame {
                name,
                kind: Kind::Sparse,
                lattice: diagonal(edges),
                positions,
                types,
                rcut,
                sel,
            }
        }

        /// (e): one cell an axis, narrower than twice the cutoff, with more
        /// atoms within the cutoff of a center than its shared buffer holds.
        fn crowded() -> Frame {
            Frame::random(
                "e: one cell an axis, crowded",
                Kind::Crowded,
                diagonal([9.0, 10.0, 11.0]),
                180,
                6.0,
                [8, 16],
                0xe,
            )
        }

        /// (g): the three entries of the lattice along the first coordinate
        /// are negative, and the first atom is at the origin: its wrapped
        /// first coordinate is a sum of negative zeros.
        fn negative_column() -> Frame {
            let lattice = [[-20.0, 3.0, 1.0], [-2.0, 22.0, -1.5], [-1.0, 2.0, 24.0]];
            let mut frame = Frame::random(
                "g: a coordinate of negative entries",
                Kind::NegativeColumn,
                lattice,
                401,
                5.0,
                [16, 32],
                0x9,
            );
            frame.positions[0] = [0.0; 3];
            frame
        }

        /// (h): a box narrower than 1 Å and a coordinate whose fraction
        /// overflows: the wrapped position of the first atom is not a number.
        fn overflow() -> Frame {
            Frame {
                name: "h: a coordinate near the largest double",
                kind: Kind::Overflow,
                lattice: diagonal([0.5, 0.6, 0.7]),
                positions: vec![
                    [1.5e308, 0.1, 0.2],
                    [0.1, 0.2, 0.3],
                    [0.3, 0.5, 0.1],
                    [0.2, 0.05, 0.6],
                    [0.45, 0.3, 0.4],
                ],
                types: vec![0, 1, 1, 0, 1],
                rcut: 2.0,
                sel: [10, 20],
            }
        }

        /// (j): two atoms in a box 0.008 Å wide at a cutoff of 4 Å: a reach
        /// past what `pack_image` holds, so every center goes serial.
        fn thin() -> Frame {
            Frame {
                name: "j: a reach past the packed images",
                kind: Kind::Thin,
                lattice: diagonal([0.008, 9.0, 9.0]),
                positions: vec![[0.001, 1.0, 1.0], [0.005, 2.5, 3.0]],
                types: vec![0, 1],
                rcut: 4.0,
                sel: [12, 24],
            }
        }

        /// The frames of the check, but those that go through one search in
        /// turn.
        fn frames() -> Vec<Frame> {
            vec![
                orthorhombic(
                    "a: orthorhombic, 4,096 atoms",
                    4096,
                    [30.5, 42.5, 54.5],
                    6.0,
                    [16, 40],
                ),
                orthorhombic(
                    "a: orthorhombic, 20,000 atoms",
                    20_000,
                    [50.0, 62.0, 74.0],
                    6.0,
                    [24, 60],
                ),
                triclinic("b: triclinic, atoms far outside", 1201, 6.0, [24, 60]),
                faces(),
                sparse(
                    "d: sparse, its grid coarsened",
                    300,
                    [200.0, 220.0, 180.0],
                    5.0,
                    [8, 16],
                ),
                crowded(),
                Frame::random(
                    "f: 2,048 cells",
                    Kind::ManyCells { multiple: true },
                    diagonal([97.0, 97.0, 49.0]),
                    3000,
                    6.0,
                    [8, 16],
                    0xf1,
                ),
                Frame::random(
                    "f: 1,331 cells",
                    Kind::ManyCells { multiple: false },
                    diagonal([67.0, 67.0, 67.0]),
                    2500,
                    6.0,
                    [8, 16],
                    0xf2,
                ),
                negative_column(),
                overflow(),
                thin(),
            ]
        }

        /// Every array of a list and the status of each center, as bits.
        struct Rows {
            index: Vec<i32>,
            delta: Vec<u64>,
            dist: Vec<u64>,
            count: Vec<i32>,
            min_distance: Vec<u64>,
            flags: Vec<i32>,
            status: Vec<i32>,
        }

        /// One search with its status mirrored, and the whole of its list.
        fn searched(
            device: &Device,
            search: &mut NeighborSearch,
            positions: &[[f64; 3]],
            types: &[i32],
            system: &[i32],
            cells: &[Cell],
            capacity: Option<usize>,
        ) -> Rows {
            let mut status = device.upload(&vec![-1i32; positions.len()]).unwrap();
            let mirror = Some(&mut status);
            let list = search
                .search(device, positions, types, system, cells, capacity, mirror)
                .unwrap();
            let bits =
                |values: Vec<f64>| -> Vec<u64> { values.into_iter().map(f64::to_bits).collect() };
            Rows {
                index: device.download(&list.index).unwrap(),
                delta: bits(device.download(&list.delta).unwrap()),
                dist: bits(device.download(&list.dist).unwrap()),
                count: device.download(&list.count).unwrap(),
                min_distance: bits(device.download(&list.min_distance).unwrap()),
                flags: device.download(&list.flags).unwrap(),
                status: device.download(&status).unwrap(),
            }
        }

        fn searched_frame(
            device: &Device,
            search: &mut NeighborSearch,
            frame: &Frame,
            capacity: Option<usize>,
        ) -> Rows {
            let cells = [frame.cell()];
            let (positions, types) = (&frame.positions, &frame.types);
            searched(device, search, positions, types, &[], &cells, capacity)
        }

        /// Holds two lists equal to the bit, and the mirror to the flags.
        fn same_rows(label: &str, got: &Rows, expected: &Rows) {
            fn first<T: PartialEq>(a: &[T], b: &[T]) -> Option<usize> {
                if a.len() != b.len() {
                    return Some(a.len().min(b.len()));
                }
                a.iter().zip(b).position(|(a, b)| a != b)
            }
            assert_eq!(first(&got.index, &expected.index), None, "{label}: index");
            assert_eq!(first(&got.delta, &expected.delta), None, "{label}: delta");
            assert_eq!(first(&got.dist, &expected.dist), None, "{label}: dist");
            assert_eq!(first(&got.count, &expected.count), None, "{label}: count");
            assert_eq!(
                first(&got.min_distance, &expected.min_distance),
                None,
                "{label}: min_distance"
            );
            assert_eq!(first(&got.flags, &expected.flags), None, "{label}: flags");
            assert_eq!(
                first(&got.status, &expected.status),
                None,
                "{label}: status"
            );
            assert_eq!(first(&got.status, &got.flags), None, "{label}: mirror");
        }

        /// Asserts that no double and no four-byte entry of an input of
        /// `natoms` atoms of one system holds the fill.
        fn no_fill(label: &str, words: &[u64], natoms: usize) {
            let doubles = 9 + 3 * natoms;
            assert!(
                !words[..doubles].contains(&FILL_WORD),
                "{label}: a double holds the fill"
            );
            assert!(
                !entries(words, doubles).contains(&FILL_ENTRY),
                "{label}: an entry holds the fill"
            );
        }

        /// Holds the input the device packed to `pack`'s, word for word,
        /// once each cell's run is put in ascending order of its atoms (the
        /// atoms with their float positions). Everything else is compared as
        /// it is, the pad half of the last word included. With
        /// `nan_position`, a position that is not a number equals one that
        /// is not a number. Returns the cells whose run the device left out
        /// of ascending order.
        fn same_words(
            label: &str,
            device: &[u64],
            host: &[u64],
            natoms: usize,
            total: usize,
            nan_position: bool,
        ) -> usize {
            assert_eq!(device.len(), host.len(), "{label}: words");
            let doubles = 9 + 3 * natoms;
            for k in 0..doubles {
                let (d, h) = (device[k], host[k]);
                let both_nan = nan_position
                    && k >= 9
                    && f64::from_bits(d).is_nan()
                    && f64::from_bits(h).is_nan();
                assert!(
                    d == h || both_nan,
                    "{label}: double {k}: {d:016x} against {h:016x}"
                );
            }
            let (d, h) = (entries(device, doubles), entries(host, doubles));
            let at_floats = HEADER;
            let at_cell_of = at_floats + 3 * natoms;
            let at_atoms = at_cell_of + 3 * natoms;
            let at_system = at_atoms + natoms;
            let at_starts = at_system + natoms;
            assert!(d.len() == h.len() && d.len() >= at_starts + total + 1);
            for range in [0..at_floats, at_cell_of..at_atoms, at_system..d.len()] {
                for k in range {
                    assert_eq!(d[k], h[k], "{label}: entry {k}");
                }
            }
            let start = &h[at_starts..=at_starts + total];
            assert_eq!(
                (start[0] as usize, start[total] as usize),
                (0, natoms),
                "{label}: the cells' entries"
            );
            let mut unordered = 0;
            for cell in 0..total {
                let (first, end) = (start[cell] as usize, start[cell + 1] as usize);
                assert!(first <= end && end <= natoms, "{label}: cell {cell}");
                let run = |halves: &[u32]| -> Vec<(u32, [u32; 3])> {
                    (first..end)
                        .map(|k| {
                            let floats = from_fn(|axis| halves[at_floats + 3 * k + axis]);
                            (halves[at_atoms + k], floats)
                        })
                        .collect()
                };
                let ascending =
                    |run: &[(u32, [u32; 3])]| run.windows(2).all(|pair| pair[0].0 < pair[1].0);
                let (mut mine, theirs) = (run(&d), run(&h));
                assert!(ascending(&theirs), "{label}: the host's run of cell {cell}");
                if !ascending(&mine) {
                    unordered += 1;
                    mine.sort_unstable_by_key(|entry| entry.0);
                }
                for ((atom, floats), (host_atom, host_floats)) in mine.iter().zip(&theirs) {
                    assert_eq!(atom, host_atom, "{label}: an atom of cell {cell}");
                    for axis in 0..3 {
                        let (f, g) = (floats[axis], host_floats[axis]);
                        let both_nan = nan_position
                            && f32::from_bits(f).is_nan()
                            && f32::from_bits(g).is_nan();
                        assert!(
                            f == g || both_nan,
                            "{label}: float {axis} of atom {atom}: {f:08x} against {g:08x}"
                        );
                    }
                }
            }
            unordered
        }

        /// What comes before a checked pack on the device.
        #[derive(Clone, Copy, PartialEq)]
        enum Before {
            /// The same search packs the frame with `pack` first, which
            /// allocates the device's input for its count of atoms.
            HostSearch,
            /// The pack follows what the search did last.
            Nothing,
            /// The counts are filled with nonzero values and their flag is
            /// cleared.
            StaleCounts,
        }

        /// What `pack` says of a frame, and what the check found.
        struct Facts {
            natoms: usize,
            cells: [usize; 3],
            reach: [usize; 3],
            total: usize,
            /// Whether the offsets of the images fit `pack_image`.
            fits: bool,
            /// `pack`'s wrapped position of the first atom, as bits.
            first: [u64; 3],
            /// The length of `pack`'s words.
            length: usize,
            /// The neighbors of each center by type, from the search that
            /// packed on the host.
            count: Vec<i32>,
        }

        /// One pack on the device, held to `pack`: the words of the input
        /// (`same_words`), the whole list against a second search kept on
        /// the host, and the counts back at zero. With `fill`, the device's
        /// input is filled first, so that a word the kernels leave unwritten
        /// shows, and the words past the input must still hold the fill;
        /// without it, only the input's own words are read back.
        fn checked_pack(
            device: &Device,
            search: &mut NeighborSearch,
            frame: &Frame,
            before: Before,
            fill: bool,
        ) -> Facts {
            let label = frame.name;
            let natoms = frame.positions.len();
            let cells = [frame.cell()];
            let (mut words, mut scratch) = (Vec::new(), Scratch::default());
            let positions = &frame.positions;
            let total = pack(&mut words, &mut scratch, positions, &[], &cells, frame.rcut).unwrap();
            let length = words.len();
            no_fill(label, &words, natoms);
            match before {
                Before::HostSearch => {
                    search.set_device_pack_atoms(Some(usize::MAX));
                    let packs = search.device_packs();
                    searched_frame(device, search, frame, None);
                    assert_eq!(search.device_packs(), packs, "{label}: kept on the host");
                    assert!(search.words == words, "{label}: the search's own packing");
                }
                Before::StaleCounts => {
                    let pack = search
                        .state
                        .as_mut()
                        .and_then(|state| state.device_pack.as_mut())
                        .expect("a pack on the device before this one");
                    let stale: Vec<i32> =
                        (0..pack.counts.len()).map(|k| 1 + (k % 5) as i32).collect();
                    device
                        .stream()
                        .memcpy_htod(&stale, &mut pack.counts)
                        .unwrap();
                    pack.clean = false;
                }
                Before::Nothing => {}
            }
            if fill {
                let state = search.state.as_mut().expect("a search before the fill");
                assert_eq!(state.list.natoms, natoms, "{label}: the state of the fill");
                let filled = vec![FILL_WORD; state.packed.len()];
                device
                    .stream()
                    .memcpy_htod(&filled, &mut state.packed)
                    .unwrap();
            }
            search.set_device_pack_atoms(Some(0));
            let (searches, packs) = (search.searches(), search.device_packs());
            let rows = searched_frame(device, search, frame, None);
            assert_eq!(
                (search.searches(), search.device_packs()),
                (searches + 1, packs + 1),
                "{label}: packed on the device"
            );
            let state = search.state.as_ref().unwrap();
            assert!(
                state.packed.len() > length,
                "{label}: no word past the input"
            );
            let input = if fill {
                let all = device.download(&state.packed).unwrap();
                no_fill(label, &all[..length], natoms);
                assert!(
                    all[length..].iter().all(|&word| word == FILL_WORD),
                    "{label}: a word past the input was written"
                );
                all
            } else {
                // Only what the kernels wrote: nothing else is initialized.
                let mut buffer = device.host_buffer();
                let own = state.packed.slice(..length);
                device.download_into(&own, &mut buffer).unwrap().to_vec()
            };
            let nan_position = frame.kind == Kind::Overflow;
            let unordered =
                same_words(label, &input[..length], &words, natoms, total, nan_position);
            let pack = state.device_pack.as_ref().unwrap();
            assert!(pack.clean, "{label}: the flag of the counts");
            let counts = device.download(&pack.counts).unwrap();
            assert_eq!(counts.len(), cells_bound(natoms, 1), "{label}: counts");
            assert!(
                counts.iter().all(|&count| count == 0),
                "{label}: a count is not back at zero"
            );
            let mut reference = NeighborSearch::new(frame.rcut, &frame.sel).unwrap();
            reference.set_device_pack_atoms(Some(usize::MAX));
            let host_rows = searched_frame(device, &mut reference, frame, None);
            assert_eq!(
                (reference.searches(), reference.device_packs()),
                (1, 0),
                "{label}: the search kept on the host"
            );
            same_rows(label, &rows, &host_rows);
            let halves = entries(&words, 9 + 3 * natoms);
            let header = &halves[..HEADER];
            let facts = Facts {
                natoms,
                cells: from_fn(|axis| header[10 + axis] as usize),
                reach: from_fn(|axis| header[13 + axis] as usize),
                total,
                fits: header[18] != 0,
                first: from_fn(|axis| words[9 + axis]),
                length,
                count: host_rows.count,
            };
            eprintln!(
                "device pack, {label}: {natoms} atoms, cells {:?}, reach {:?}, {unordered} of {total} runs out of ascending order",
                facts.cells, facts.reach
            );
            facts
        }

        /// Asserts from the host's side that a frame is what it is named
        /// for: from `pack`'s words, from the host's arithmetic repeated
        /// here, or from the list of the search that packed on the host.
        fn named_for(frame: &Frame, facts: &Facts) {
            let name = frame.name;
            let lattice = &frame.lattice;
            let natoms = frame.positions.len();
            let flat: Vec<f64> = lattice.iter().flatten().copied().collect();
            let diagonal_only = (0..9).all(|k| (k % 4 == 0) == (flat[k] != 0.0));
            match frame.kind {
                Kind::Orthorhombic => assert!(diagonal_only, "{name}"),
                Kind::Triclinic => {
                    let inverse = inverse(lattice).unwrap();
                    assert!(flat.iter().all(|v| *v != 0.0), "{name}");
                    assert!(flat.iter().any(|v| *v < 0.0), "{name}");
                    assert!(inverse.iter().flatten().all(|v| *v != 0.0), "{name}");
                    let fractions: Vec<[f64; 3]> = frame
                        .positions
                        .iter()
                        .map(|p| fraction(&inverse, p))
                        .collect();
                    let outside = fractions
                        .iter()
                        .filter(|f| f.iter().any(|v| !(0.0..1.0).contains(v)))
                        .count();
                    assert!(outside >= 200, "{name}: {outside} atoms outside the cell");
                    for axis in 0..3 {
                        assert!(
                            fractions.iter().any(|f| f[axis] < -5.0)
                                && fractions.iter().any(|f| f[axis] > 5.0),
                            "{name}: axis {axis}"
                        );
                    }
                    assert!(
                        frame.positions.iter().flatten().any(|v| *v < -100.0),
                        "{name}"
                    );
                }
                Kind::Faces => {
                    assert!(diagonal_only, "{name}");
                    assert_eq!(facts.cells, [8, 7, 9], "{name}");
                    let inverse = inverse(lattice).unwrap();
                    let bits = |p: &[f64; 3]| p.map(f64::to_bits);
                    assert_eq!(bits(&frame.positions[0]), [0; 3], "{name}");
                    let minus_zero = (-0.0f64).to_bits();
                    for axis in 0..3 {
                        assert!(
                            frame
                                .positions
                                .iter()
                                .any(|p| p[axis].to_bits() == minus_zero),
                            "{name}: no -0.0 along axis {axis}"
                        );
                        // The wrap's `>= 1.0` branch.
                        let wraps_to_one = |p: &[f64; 3]| {
                            let v = fraction(&inverse, p)[axis];
                            v - v.floor() == 1.0
                        };
                        assert!(
                            frame.positions.iter().any(wraps_to_one),
                            "{name}: no fraction of 1.0 along axis {axis}"
                        );
                    }
                }
                Kind::Sparse => {
                    assert!(diagonal_only, "{name}");
                    let by_cutoff: usize = (0..3)
                        .map(|axis| grid_axis(lattice[axis][axis], frame.rcut).0)
                        .product();
                    assert!(
                        facts.total < by_cutoff && facts.total <= cell_limit(natoms),
                        "{name}: {} cells, {by_cutoff} by the cutoff",
                        facts.total
                    );
                }
                Kind::Crowded => {
                    assert_eq!(facts.cells, [1, 1, 1], "{name}");
                    assert!(
                        (0..3).all(|axis| lattice[axis][axis] < 2.0 * frame.rcut),
                        "{name}"
                    );
                    let slots: usize = frame.sel.iter().sum();
                    let capacity = (slots + slots / 2 + 32).min(max_capacity(2, WARPS_PER_CENTER));
                    let crowd =
                        |atom: usize| (facts.count[2 * atom] + facts.count[2 * atom + 1]) as usize;
                    assert!(
                        (0..natoms).any(|atom| crowd(atom) > capacity),
                        "{name}: no center past its shared buffer"
                    );
                }
                Kind::ManyCells { multiple } => {
                    assert!(facts.total > STARTS_BLOCK, "{name}: {} cells", facts.total);
                    assert_eq!(facts.total % STARTS_BLOCK == 0, multiple, "{name}");
                }
                Kind::NegativeColumn => {
                    assert!((0..3).all(|b| lattice[b][0] < 0.0), "{name}");
                    assert_eq!(frame.positions[0].map(f64::to_bits), [0; 3], "{name}");
                    assert_eq!(facts.first[0], 0x8000_0000_0000_0000, "{name}");
                }
                Kind::Overflow => {
                    assert!(
                        diagonal_only && (0..3).all(|axis| lattice[axis][axis] < 1.0),
                        "{name}"
                    );
                    assert!(frame.positions[0][0] > 1e308, "{name}");
                    assert!(
                        facts
                            .first
                            .iter()
                            .all(|&bits| f64::from_bits(bits).is_nan()),
                        "{name}"
                    );
                }
                Kind::Thin => {
                    assert!(!facts.fits, "{name}: entry 18 of the header");
                    assert!(facts.reach.iter().any(|&reach| reach >= 500), "{name}");
                }
            }
        }

        /// Items 10, 12 and 14 of amendment 7 of PR D's rule: every frame
        /// through a search of its own, which packs it with `pack`, has its
        /// input filled and packs it again on the device.
        #[test]
        fn the_device_packs_the_words_of_the_host() {
            let Some(device) = device() else { return };
            let mut all = Vec::new();
            for frame in frames() {
                let mut search = NeighborSearch::new(frame.rcut, &frame.sel).unwrap();
                let facts = checked_pack(device, &mut search, &frame, Before::HostSearch, true);
                named_for(&frame, &facts);
                all.push(facts);
            }
            // An even count of cells leaves half of the last word: the pad,
            // which the check compares and tests as an entry. An odd count
            // leaves none, and the word past the input holds the fill.
            for facts in &all {
                let entries = HEADER + 8 * facts.natoms + facts.total + 1;
                assert_eq!(entries % 2 == 1, facts.total % 2 == 0);
                assert_eq!(facts.length, 9 + 3 * facts.natoms + entries.div_ceil(2));
            }
            let differ = |c: &[usize; 3]| c[0] != c[1] && c[1] != c[2] && c[0] != c[2];
            assert!(all.iter().any(|facts| differ(&facts.cells)));
            assert!(all
                .iter()
                .any(|facts| facts.reach.iter().any(|&reach| reach != facts.reach[0])));
            assert!(all.iter().any(|facts| facts.total % 2 == 0));
            assert!(all
                .iter()
                .any(|facts| facts.total > 1 && facts.total % 2 == 1));
            assert!(all.iter().any(|facts| facts.natoms % 2 == 1));
        }

        /// Item 13: counts left nonzero, with their flag cleared, are
        /// cleared before the next pack. In a sparse frame a stale count of
        /// an empty cell would move every later cell.
        #[test]
        fn counts_left_nonzero_are_cleared_before_a_pack() {
            let Some(device) = device() else { return };
            for frame in [
                sparse(
                    "stale counts, sparse",
                    300,
                    [200.0, 220.0, 180.0],
                    5.0,
                    [8, 16],
                ),
                orthorhombic(
                    "stale counts, 4,096 atoms",
                    4096,
                    [30.5, 42.5, 54.5],
                    6.0,
                    [16, 40],
                ),
            ] {
                let mut search = NeighborSearch::new(frame.rcut, &frame.sel).unwrap();
                checked_pack(device, &mut search, &frame, Before::HostSearch, true);
                checked_pack(device, &mut search, &frame, Before::StaleCounts, true);
                checked_pack(device, &mut search, &frame, Before::Nothing, true);
            }
        }

        /// Item 14 (i): frames of other grids in turn through one search at
        /// one count of atoms, with a pack on the device at another count
        /// and a search packed on the host in between. The counts and the
        /// cursors of one grid are those the next one starts from.
        #[test]
        fn one_search_packs_frames_of_other_grids_in_turn() {
            let Some(device) = device() else { return };
            let (natoms, rcut, sel) = (1201, 6.0, [24, 60]);
            let skewed = triclinic("i: (b)'s lattice", natoms, rcut, sel);
            let boxed = orthorhombic("i: (a)'s lattice", natoms, [30.5, 42.5, 54.5], rcut, sel);
            let wide = sparse("i: (d)'s lattice", natoms, [200.0, 220.0, 180.0], rcut, sel);
            let other = orthorhombic("i: another count", 700, [30.5, 42.5, 54.5], rcut, sel);
            let mut search = NeighborSearch::new(rcut, &sel).unwrap();
            let mut totals = Vec::new();
            let mut step = |search: &mut NeighborSearch, frame: &Frame, before: Before| {
                let facts = checked_pack(device, search, frame, before, true);
                // Each frame is what its name says: (d)'s lattice is a grid
                // coarsened below what the cutoff alone gives.
                named_for(frame, &facts);
                totals.push(facts.total);
            };
            step(&mut search, &skewed, Before::HostSearch);
            step(&mut search, &other, Before::HostSearch);
            step(&mut search, &boxed, Before::HostSearch);
            // A search that packs with `pack`, between two packs on the
            // device.
            search.set_device_pack_atoms(Some(usize::MAX));
            let packs = search.device_packs();
            searched_frame(device, &mut search, &wide, None);
            assert_eq!(search.device_packs(), packs);
            step(&mut search, &wide, Before::Nothing);
            step(&mut search, &skewed, Before::Nothing);
            step(&mut search, &boxed, Before::Nothing);
            // The grids of the last four packs: fewer cells, then more.
            let [.., boxed_cells, wide_cells, skewed_cells, again] = totals[..] else {
                panic!("six packs")
            };
            assert_eq!(boxed_cells, again);
            assert!(wide_cells > boxed_cells && boxed_cells > skewed_cells);
            assert!(wide_cells > STARTS_BLOCK);
            assert_eq!(search.device_packs(), 6);
        }

        /// A pack on the device through a search that has done nothing
        /// before it, with no fill: every word the search and this check
        /// read was written by the kernels. For the sanitizer's initcheck.
        #[test]
        fn a_fresh_search_packs_on_the_device() {
            let Some(device) = device() else { return };
            let frame = sparse(
                "a fresh search, sparse",
                300,
                [200.0, 220.0, 180.0],
                5.0,
                [8, 16],
            );
            let mut search = NeighborSearch::new(frame.rcut, &frame.sel).unwrap();
            let facts = checked_pack(device, &mut search, &frame, Before::Nothing, false);
            named_for(&frame, &facts);
            assert_eq!((search.searches(), search.device_packs()), (1, 1));
        }

        /// Item 11: the list does not depend on the order of the atoms
        /// within a cell. The words are `pack`'s with every cell's run
        /// reversed; none of the kernels of the packing runs.
        #[test]
        fn the_list_does_not_depend_on_the_order_within_a_cell() {
            let Some(device) = device() else { return };
            let narrow = Frame::random(
                "narrower than the cutoff",
                Kind::Orthorhombic,
                diagonal([3.5, 9.0, 9.0]),
                60,
                5.0,
                [80, 160],
                0x11,
            );
            let skewed = triclinic("triclinic", 1201, 6.0, [24, 60]);
            for frame in [skewed, narrow, crowded()] {
                let natoms = frame.positions.len();
                for capacity in [None, Some(0), Some(7)] {
                    let label = format!("{}, capacity {capacity:?}", frame.name);
                    let run = |reverse: bool| {
                        let mut search = NeighborSearch::new(frame.rcut, &frame.sel).unwrap();
                        // On the host whatever the default is: the switch
                        // is in `pack`'s path.
                        search.set_device_pack_atoms(Some(usize::MAX));
                        search.reverse_runs = reverse;
                        let rows = searched_frame(device, &mut search, &frame, capacity);
                        assert_eq!((search.searches(), search.device_packs()), (1, 0));
                        (rows, search.words)
                    };
                    let ((plain, words), (reversed, reversed_words)) = (run(false), run(true));
                    // The reversal changed the runs and nothing else.
                    let (mut scratch, mut packed) = (Scratch::default(), Vec::new());
                    let cells = [frame.cell()];
                    let positions = &frame.positions;
                    let total = pack(
                        &mut packed,
                        &mut scratch,
                        positions,
                        &[],
                        &cells,
                        frame.rcut,
                    )
                    .unwrap();
                    assert!(packed == words, "{label}");
                    let unordered =
                        same_words(&label, &reversed_words, &words, natoms, total, false);
                    assert!(unordered > 0, "{label}: no run was reversed");
                    same_rows(&label, &reversed, &plain);
                }
            }
        }

        /// Item 15: which searches the device packs, counted after every
        /// search. With the threshold at zero, one more after a search of
        /// one periodic system named by no list, and the same after a
        /// search kept on the host by the threshold, of an open cell, of
        /// several systems, and of one periodic system named by a list.
        #[test]
        fn the_device_packs_one_unnamed_periodic_system_of_enough_atoms() {
            let Some(device) = device() else { return };
            let frame = orthorhombic("counted", 200, [13.0, 14.0, 15.0], 4.0, [20, 40]);
            let natoms = frame.positions.len();
            let (positions, types, cell) = (&frame.positions, &frame.types, frame.cell());
            let mut search = NeighborSearch::new(frame.rcut, &frame.sel).unwrap();
            let mut counted = (0, 0);
            let mut run = |search: &mut NeighborSearch,
                           threshold: usize,
                           system: &[i32],
                           positions: &[[f64; 3]],
                           types: &[i32],
                           cells: &[Cell],
                           on_device: bool| {
                search.set_device_pack_atoms(Some(threshold));
                assert_eq!(search.device_pack_atoms(), Some(threshold));
                let rows = searched(device, search, positions, types, system, cells, None);
                counted = (counted.0 + 1, counted.1 + usize::from(on_device));
                assert_eq!((search.searches(), search.device_packs()), counted);
                rows
            };
            let one = [cell];
            let unnamed = run(&mut search, 0, &[], positions, types, &one, true);
            // Kept on the host by the threshold, and on the device from it.
            run(&mut search, natoms + 1, &[], positions, types, &one, false);
            run(&mut search, natoms, &[], positions, types, &one, true);
            run(&mut search, usize::MAX, &[], positions, types, &one, false);
            // An open cell.
            run(&mut search, 0, &[], positions, types, &[Cell::Open], false);
            // Two systems: the frame twice.
            let twice: Vec<[f64; 3]> = positions.iter().chain(positions).copied().collect();
            let types_twice: Vec<i32> = types.iter().chain(types).copied().collect();
            let system: Vec<i32> = (0..2 * natoms).map(|atom| (atom / natoms) as i32).collect();
            let two = [cell, cell];
            run(&mut search, 0, &system, &twice, &types_twice, &two, false);
            // One periodic system named by a list of zeros: packed on the
            // host, with the list of the same search named by no list.
            let zeros = vec![0; natoms];
            let named = run(&mut search, 0, &zeros, positions, types, &one, false);
            same_rows("named by a list of zeros", &named, &unnamed);
            let again = run(&mut search, 0, &[], positions, types, &one, true);
            same_rows("named by no list", &again, &unnamed);
            // `None` restores the default.
            search.set_device_pack_atoms(None);
            assert_eq!(search.device_pack_atoms(), None);
        }

        /// A search left at its default follows `OMNIMD_DEVICE_PACK_ATOMS`:
        /// with the variable at 0 the device packs a small periodic frame,
        /// and without it the host does. The one test here that sets no
        /// threshold, so that a run of the suites with the variable set
        /// shows it took the device's path.
        #[test]
        fn a_search_left_at_its_default_follows_the_variable() {
            let Some(device) = device() else { return };
            let frame = orthorhombic("by default", 200, [13.0, 14.0, 15.0], 4.0, [20, 40]);
            let natoms = frame.positions.len();
            let variable = std::env::var(DEVICE_PACK_VARIABLE).ok();
            let threshold = match &variable {
                Some(text) => text.trim().parse::<usize>().unwrap(),
                None => DEVICE_PACK_ATOMS,
            };
            // Fewer atoms than any default this crate takes.
            assert!(natoms < DEVICE_PACK_ATOMS);
            let mut search = NeighborSearch::new(frame.rcut, &frame.sel).unwrap();
            assert_eq!(search.device_pack_atoms(), None);
            let rows = searched_frame(device, &mut search, &frame, None);
            let packs = usize::from(natoms >= threshold);
            assert_eq!((search.searches(), search.device_packs()), (1, packs));
            let mut host = NeighborSearch::new(frame.rcut, &frame.sel).unwrap();
            host.set_device_pack_atoms(Some(usize::MAX));
            let host_rows = searched_frame(device, &mut host, &frame, None);
            assert_eq!(host.device_packs(), 0);
            same_rows(frame.name, &rows, &host_rows);
            eprintln!(
                "device pack, by default: {DEVICE_PACK_VARIABLE} {variable:?}, {packs} of 1 search packed on the device"
            );
        }
    }
}

#[cfg(test)]
mod reference;
