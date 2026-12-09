#pragma once

#include "tet_mesh.hpp"

// Stage 5b (geometry): per-cell face lists, volumes and centroids, on top of tet_mesh.hpp's faces.
// Called by Mesh::update_cells (3D: voronoi_mesh.hpp; 2D: voronoi_mesh_2d.hpp): cells or cells_incremental.
// Same namespace as tet_mesh.hpp, which it needs for Box, Vec3 and the face arrays.
namespace tet_mesh {

// Per-cell face lists (CSR) and cell geometry: cell i's faces are face(start(i)) .. face(start(i + 1) - 1) in increasing
// id of the other particle; volume and centroid (relative to the generator) are summed in that order, so run to run the same.
template <class MemorySpace, int D = 3>
struct CellFaces {
    Kokkos::View<int*, MemorySpace> start, face;
    Kokkos::View<int*, MemorySpace> cursor;  // fill positions while building
    Kokkos::View<double*, MemorySpace> volume;
    Kokkos::View<double* [D], Kokkos::LayoutRight, MemorySpace> centroid;
    Kokkos::View<char*, MemorySpace> scan_temp;  // CUB's temporary storage of scan_starts
    mutable Kokkos::View<int, MemorySpace> sort_count;  // compacted count of marked==2 cells for CellSortWarp
};

// start[0, n] := its exclusive prefix sum, in place (counts in start(0..n-1), start(n) = 0 on entry): CUB's scan on CUDA
// (a tenth of a Kokkos scan's time), a Kokkos scan elsewhere. `temp`: CUB's temporary storage, grown when needed.
// Used by: cells, detail::finish_incremental.
template <class ExecSpace>
void scan_starts(const ExecSpace& exec, const Kokkos::View<int*, typename ExecSpace::memory_space>& start, int n,
                 Kokkos::View<char*, typename ExecSpace::memory_space>& temp) {
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<ExecSpace, Kokkos::Cuda>) {
        std::size_t bytes = 0;
        cub::DeviceScan::ExclusiveSum(nullptr, bytes, start.data(), start.data(), n + 1, exec.cuda_stream());
        if (temp.extent(0) < bytes) Kokkos::realloc(Kokkos::WithoutInitializing, temp, bytes + bytes / 4);
        bytes = temp.extent(0);
        cub::DeviceScan::ExclusiveSum(temp.data(), bytes, start.data(), start.data(), n + 1, exec.cuda_stream());
        return;
    }
#elif defined(KOKKOS_ENABLE_HIP)
    if constexpr (std::is_same_v<ExecSpace, Kokkos::HIP>) {
        std::size_t bytes = 0;
        (void)hipcub::DeviceScan::ExclusiveSum(nullptr, bytes, start.data(), start.data(), n + 1, exec.hip_stream());
        if (temp.extent(0) < bytes) Kokkos::realloc(Kokkos::WithoutInitializing, temp, bytes + bytes / 4);
        bytes = temp.extent(0);
        (void)hipcub::DeviceScan::ExclusiveSum(temp.data(), bytes, start.data(), start.data(), n + 1, exec.hip_stream());
        return;
    }
#endif
    (void)temp;
    Kokkos::parallel_scan(
        "tet_mesh::cell_face_start", Kokkos::RangePolicy<ExecSpace>(exec, 0, n + 1),
        KOKKOS_LAMBDA(int i, int& sum, bool final) {
            const int count = start(i);
            if (final) start(i) = sum;
            sum += count;
        });
}

// A list entry is a face number, with bit 31 set when the cell does not own the face if the owner bit is on (3D
// Layout::owner_bit); readers take the face with list_face. Used by: every reader of CellFaces::face.
constexpr int not_owned = static_cast<int>(0x80000000u);
KOKKOS_INLINE_FUNCTION int list_face(int entry) { return entry & 0x7fffffff; }

// Bytes of scratch cells() needs for `faces` faces: the other particle of
// each list entry.
inline std::size_t cells_scratch_bytes(int faces) { return 2 * static_cast<std::size_t>(faces) * sizeof(int); }

namespace detail {

// In D dimensions a cell's pyramid over a face has volume |A.d| / (2D)
// and its centroid at D / (D + 1) of the way from the generator to the face
// centroid (3D: 1/6 and 3/4).
template <int D>
constexpr double pyramid_volume = 1.0 / (2 * D);
// Fraction of the generator-to-face-centroid distance at which a pyramid's centroid lies, D / (D + 1).
// Used by: CellLists::finish.
template <int D>
constexpr double pyramid_centroid = static_cast<double>(D) / (D + 1);

// Face f's area vector A and centroid c (relative to the owner): stored (Geometry) or from its ring (FaceGeometry).
template <class Ar, class Memory, int D>
KOKKOS_INLINE_FUNCTION void face_of(const Geometry<Memory, D>& g, int f, VecN<D>& A, VecN<D>& c) {
    A = row<D>(g.area, f);
    if (g.centroid32.extent(0) > 0)
        c = row<D>(g.centroid32, f);
    else
        c = row<D>(g.centroid, f);
}
// The same from the face's ring (Layout::faces_on_read). Used by: pyramid.
template <class Ar, class Memory, class X>
KOKKOS_INLINE_FUNCTION void face_of(const FaceGeometry<Memory, X>& g, int f, Vec3& A, Vec3& c) {
    g.template face_as<Ar>(f, A, c);
}

// Cell i's pyramid over face f (other particle j): 2D times its volume, |A.d| (A parallel to d up to rounding),
// and the face centroid c relative to i (given relative to the owner, the lower id); in arithmetic Ar (Fused, Rounded).
template <int D, class Ar, class X, class Faces>
KOKKOS_INLINE_FUNCTION double pyramid(const X& x, const exact_predicates::BoxN<D>& box, const Faces& faces, int i,
                                      int j, int f, VecN<D>& c) {
    const VecN<D> d = snapped_difference<D>(row<D>(x, j) - row<D>(x, i), box);
    VecN<D> A;
    face_of<Ar>(faces, f, A, c);
    if (j < i) c = Ar::add(c, d);
    return Kokkos::abs(Ar::dot(A, d));
}
// Overload for stored Geometry: handles Layout::scalar_areas (area_mag) and Layout::tangent_centroids (centroid_tan).
template <int D, class Ar, class X, class Memory>
KOKKOS_INLINE_FUNCTION double pyramid(const X& x, const exact_predicates::BoxN<D>& box, const Geometry<Memory, D>& g,
                                      int i, int j, int f, VecN<D>& c) {
    const VecN<D> d = snapped_difference<D>(row<D>(x, j) - row<D>(x, i), box);
    if constexpr (D == 3) {
        if (g.centroid_tan.extent(0) > 0) {
            const Vec3 d_oj = i < j ? d : Vec3{-d.x, -d.y, -d.z};
            c = unpack_tangent_centroid(d_oj, g.centroid_tan(f));
            if (j < i) c = Ar::add(c, d);
            if (g.area_mag.extent(0) > 0) return g.area_mag(f) * Kokkos::sqrt(Ar::dot(d, d));
            return Kokkos::abs(Ar::dot(row<3>(g.area, f), d));
        }
    }
    if (g.area_mag.extent(0) > 0) {
        c = g.centroid32.extent(0) > 0 ? row<D>(g.centroid32, f) : row<D>(g.centroid, f);
        if (j < i) c = Ar::add(c, d);
        return g.area_mag(f) * Kokkos::sqrt(Ar::dot(d, d));
    }
    VecN<D> A;
    face_of<Ar>(g, f, A, c);
    if (j < i) c = Ar::add(c, d);
    return Kokkos::abs(Ar::dot(A, d));
}

// True only for stored 3D Geometry (which may hold centroid_tan).
template <class Faces>
struct has_tangent_centroids : std::false_type {};
// Specialisation for 3D stored Geometry.
template <class Memory>
struct has_tangent_centroids<Geometry<Memory, 3>> : std::true_type {};

// False for non-3D or on-the-fly face geometry.
template <class Faces>
inline bool geometry_uses_tangent(const Faces&) {
    return false;
}
// True when 3D stored Geometry carries packed tangent-plane centroids.
template <class Memory>
inline bool geometry_uses_tangent(const Geometry<Memory, 3>& g) {
    return g.centroid_tan.extent(0) > 0;
}

// Cell i's pyramid over face f from Geometry::pyramid, when stored: the same bits as pyramid() (the other particle is
// the owner unless i is, as the owner is the lower id), without reading the area or, for the owner, any position.
template <int D, class Ar, class X, class Faces, class Ints>
KOKKOS_INLINE_FUNCTION bool stored_pyramid(const X&, const exact_predicates::BoxN<D>&, const Faces&, const Ints&, int,
                                           int, double&, VecN<D>&) {
    return false;
}
// The same for stored faces (Geometry, non-tangent centroids): reads Geometry::pyramid if it was written.
template <int D, class Ar, class X, class Memory, class Ints>
KOKKOS_INLINE_FUNCTION bool stored_pyramid(const X& x, const exact_predicates::BoxN<D>& box,
                                           const Geometry<Memory, D>& g, const Ints& owner, int i, int f, double& p,
                                           VecN<D>& c) {
    if (g.pyramid.extent(0) == 0) return false;
    c = g.centroid32.extent(0) > 0 ? row<D>(g.centroid32, f) : row<D>(g.centroid, f);
    const int j = owner(f);
    if (j != i) c = Ar::add(c, snapped_difference<D>(row<D>(x, j) - row<D>(x, i), box));
    p = g.pyramid(f);
    return true;
}

// Sort cell i's list entries [begin, end) by the other particle, the XOR of
// the face's two particles and i. `other`: room for the keys.
template <class Ints, class Others, class Const>
KOKKOS_INLINE_FUNCTION void sort_list(const Ints& face, const Others& other, const Const& owner, const Const& neighbour,
                                      int i, int begin, int end) {
    for (int a = begin; a < end; ++a) other(a) = owner(list_face(face(a))) ^ neighbour(list_face(face(a))) ^ i;
    for (int a = begin + 1; a < end; ++a) {
        const int k = other(a), f = face(a);
        int b = a;
        for (; b > begin && other(b - 1) > k; --b) {
            other(b) = other(b - 1);
            face(b) = face(b - 1);
        }
        other(b) = k;
        face(b) = f;
    }
}

// The sums of cells(), viewed through this: the lists of the `marked` cells (all if `all`) are sorted and in `face`;
// an unmarked cell's list is its old list (old_start, old_face) under new numbers (renumber), still sorted.
template <int D, class Ar, bool TanCent, class X, class Faces, class Ints, class Const, class Mark, class Vol, class Cent, class Map>
struct CellLists {
    using Arith = Ar;
    static constexpr bool tangent = TanCent;
    X x;
    exact_predicates::BoxN<D> box;
    Faces faces;  // Geometry (stored) or FaceGeometry
    Ints start, face;
    Const old_start, old_face;
    Map renumber;  // old face -> new face (-1: none), a View or tet_mesh::Renumber
    Const owner, neighbour;
    Mark marked;
    Vol volume;
    Cent cell_centroid;
    int n;
    bool all, owner_bit;

    KOKKOS_INLINE_FUNCTION bool kept(int i) const { return !all && !marked(i); }
    // List entry `at` of a cell, moved into `face` if it is kept (its owner bit stays: the owner does not change).
    KOKKOS_INLINE_FUNCTION int entry(int begin, int from, int at, bool is_kept) const {
        if (!is_kept) return face(begin + at);
        const int old = old_face(from + at), f = renumber(list_face(old)) | (old & not_owned);
        face(begin + at) = f;
        return f;
    }
    KOKKOS_INLINE_FUNCTION double side(int i, const VecN<D>& xi, int entry, VecN<D>& c) const {
        const int f = list_face(entry);
        if constexpr (TanCent && D == 3 && has_tangent_centroids<Faces>::value) {
            bool owned;
            int j;
            if (owner_bit) {
                owned = entry >= 0;
                j = owned ? neighbour(f) : owner(f);
            } else {
                const int o = owner(f);
                owned = (o == i);
                j = owned ? neighbour(f) : o;
            }
            const Vec3 d = snapped_difference<3>(row<3>(x, j) - xi, box);
            c = unpack_tangent_centroid_side(d, owned, faces.centroid_tan(f));
            if (faces.pyramid.extent(0) > 0) return faces.pyramid(f);
            if (faces.area_mag.extent(0) > 0) return faces.area_mag(f) * Kokkos::sqrt(Ar::dot(d, d));
            return Kokkos::abs(Ar::dot(row<3>(faces.area, f), d));
        } else {
            (void)xi;
            double p;
            if (stored_pyramid<D, Ar>(x, box, faces, owner, i, f, p, c)) return p;
            return pyramid<D, Ar>(x, box, faces, i, owner(f) ^ neighbour(f) ^ i, f, c);
        }
    }
    KOKKOS_INLINE_FUNCTION void finish(int i, double v, VecN<D> moment) const {
        volume(i) = Ar::mul(v, pyramid_volume<D>);
        store(cell_centroid, i, Ar::mul(moment, pyramid_centroid<D> / v));
    }
    // The sequential sum of one cell.
    KOKKOS_INLINE_FUNCTION void sum(int i) const {
        const int begin = start(i), length = start(i + 1) - begin, from = all ? 0 : old_start(i);
        const bool is_kept = kept(i);
        VecN<D> xi{};
        if constexpr (TanCent && D == 3) xi = row<D>(x, i);
        double v = 0;
        VecN<D> moment{};
        for (int at = 0; at < length; ++at) {
            VecN<D> c;
            const double p = side(i, xi, entry(begin, from, at, is_kept), c);
            v += p;
            moment = Ar::add(moment, Ar::mul(c, p));
        }
        finish(i, v, moment);
    }
};

#if defined(KOKKOS_ENABLE_CUDA)
// Sorting on CUDA, a warp per cell: lane l holds entry l, a warp bitonic sort.
template <class Ints, class Others, class Const, class Marks>
struct CellSortWarp {
    static constexpr int warps = 4;  // cells per block
    Ints start, face, list;
    Others other;
    Const owner, neighbour;
    Marks marked;
    int n;
    bool all, use_list;

    KOKKOS_FUNCTION void operator()(const typename Kokkos::TeamPolicy<Kokkos::Cuda>::member_type& member) const {
        const int idx = member.league_rank() * warps + member.team_rank();
        if (idx >= n) return;
        const int i = use_list ? list(idx) : idx;
        if (!use_list && !(all || marked(i) == 2)) return;
#if defined(__CUDA_ARCH__)
        const int begin = start(i), end = start(i + 1);
        constexpr unsigned everyone = 0xffffffffu;
        const int l = threadIdx.x;
        if (end - begin > 32) {
            if (l == 0) sort_list(face, other, owner, neighbour, i, begin, end);
            return;
        }
        int key = 0x7fffffff, f = -1;
        if (begin + l < end) {
            f = face(begin + l);
            key = owner(list_face(f)) ^ neighbour(list_face(f)) ^ i;
        }
        for (int size = 2; size <= 32; size <<= 1)
            for (int stride = size / 2; stride > 0; stride >>= 1) {
                const int other_key = __shfl_xor_sync(everyone, key, stride);
                const int other_f = __shfl_xor_sync(everyone, f, stride);
                const bool ascending = (l & size) == 0, lower = (l & stride) == 0;
                if ((other_key < key) == (lower == ascending) && other_key != key) {
                    key = other_key;
                    f = other_f;
                }
            }
        if (begin + l < end) face(begin + l) = f;
#endif
    }
};

// The sums on CUDA: a warp holds 32 / lanes cells, the lanes of a cell gather its list a batch at a time, in list order,
// so the bits equal the sequential loop of CellLists::sum (a pyramid of zero past the list's end changes nothing).
template <class Lists, int D>
struct CellSumsWarp {
    static constexpr int warps = 4, lanes = 4, cells = 32 / lanes;
    static constexpr int block = warps * cells;  // cells per block
    Lists lists;

    KOKKOS_FUNCTION void operator()(const typename Kokkos::TeamPolicy<Kokkos::Cuda>::member_type& member) const {
#if defined(__CUDA_ARCH__)
        constexpr unsigned everyone = 0xffffffffu;
        const int l = threadIdx.x, lane = l % lanes, first = l - lane;
        const int i = (member.league_rank() * warps + member.team_rank()) * cells + l / lanes;
        const bool real = i < lists.n;
        const int begin = real ? lists.start(i) : 0, length = real ? lists.start(i + 1) - begin : 0;
        const int from = real && !lists.all ? lists.old_start(i) : 0;
        const bool is_kept = real && lists.kept(i);
        int batches = (length + lanes - 1) / lanes;
        for (int stride = lanes; stride < 32; stride <<= 1)
            batches = Kokkos::max(batches, __shfl_xor_sync(everyone, batches, stride));
        double v = 0;
        VecN<D> moment{};
        VecN<D> xi{};
        if constexpr (Lists::tangent && D == 3) {
            if (real) xi = row<D>(lists.x, i);
        }
        for (int b = 0; b < batches; ++b) {
            const int at = lane + b * lanes;
            double p = 0;
            VecN<D> c{};
            if (at < length) p = lists.side(i, xi, lists.entry(begin, from, at, is_kept), c);
            for (int r = 0; r < lanes; ++r) {
                const double pr = __shfl_sync(everyone, p, first + r);
                VecN<D> cr;
                cr.x = __shfl_sync(everyone, c.x, first + r);
                cr.y = __shfl_sync(everyone, c.y, first + r);
                if constexpr (D == 3) cr.z = __shfl_sync(everyone, c.z, first + r);
                v += pr;
                moment = Lists::Arith::add(moment, Lists::Arith::mul(cr, pr));
            }
        }
        if (real && lane == 0) lists.finish(i, v, moment);
#endif
    }
};
#endif

// Sort the `marked` lists (all if `all`), then sum every cell over its faces (Geometry or FaceGeometry).
template <int D, class Ar, bool TanCent, class ExecSpace, class X, class Faces, class Others, class Marks, class Renumber>
void sort_and_sum_as(const ExecSpace& exec, const X& x, const exact_predicates::BoxN<D>& box, const Faces& geometry,
                     const CellFaces<typename ExecSpace::memory_space, D>& out,
                     const Kokkos::View<const int*, typename ExecSpace::memory_space>& old_start,
                     const Kokkos::View<const int*, typename ExecSpace::memory_space>& old_face,
                     const Renumber& renumber, const Kokkos::View<const int*, typename ExecSpace::memory_space>& owner,
                     const Kokkos::View<const int*, typename ExecSpace::memory_space>& neighbour, const Others& other,
                     const Marks& marked, bool all, bool sort, bool owner_bit) {
    using Memory = typename ExecSpace::memory_space;
    using Const = Kokkos::View<const int*, Memory>;
    using Ints = Kokkos::View<int*, Memory>;
    using Lists = CellLists<D, Ar, TanCent, X, Faces, Ints, Const, Marks, Kokkos::View<double*, Memory>,
                            Kokkos::View<double* [D], Kokkos::LayoutRight, Memory>, Renumber>;
    const int n = static_cast<int>(out.volume.extent(0));
    const Lists lists{x,     box,       geometry, out.start,  out.face,     old_start, old_face,  renumber,
                      owner, neighbour, marked,   out.volume, out.centroid, n,         all,       owner_bit};
#if defined(KOKKOS_ENABLE_CUDA)
    if constexpr (std::is_same_v<ExecSpace, Kokkos::Cuda>) {
        using Sort = CellSortWarp<Ints, Others, Const, Marks>;
        using Sums = CellSumsWarp<Lists, D>;
        if (sort) {
            if (!all && out.cursor.extent(0) >= static_cast<std::size_t>(n)) {
                if (!out.sort_count.data())
                    out.sort_count = Kokkos::View<int, Memory>(Kokkos::view_alloc(exec, "cell_sort_count"));
                const auto cnt = out.sort_count;
                Kokkos::deep_copy(exec, cnt, 0);
                const auto list = out.cursor;
                Kokkos::parallel_for(
                    "tet_mesh::sort_compact", Kokkos::RangePolicy<ExecSpace>(exec, 0, n), KOKKOS_LAMBDA(int i) {
                        if (marked(i) == 2) list(Kokkos::atomic_fetch_add(cnt.data(), 1)) = i;
                    });
                int n_sort = 0;
                Kokkos::deep_copy(exec, n_sort, cnt);
                exec.fence();
                if (n_sort > 0)
                    Kokkos::parallel_for(
                        "tet_mesh::cell_sort",
                        Kokkos::TeamPolicy<ExecSpace>(exec, (n_sort + Sort::warps - 1) / Sort::warps, Sort::warps, 32),
                        Sort{out.start, out.face, list, other, owner, neighbour, marked, n_sort, false, true});
            } else {
                Kokkos::parallel_for(
                    "tet_mesh::cell_sort",
                    Kokkos::TeamPolicy<ExecSpace>(exec, (n + Sort::warps - 1) / Sort::warps, Sort::warps, 32),
                    Sort{out.start, out.face, out.cursor, other, owner, neighbour, marked, n, all, false});
            }
        }
        Kokkos::parallel_for("tet_mesh::cell_sums",
                             Kokkos::TeamPolicy<ExecSpace>(exec, (n + Sums::block - 1) / Sums::block, Sums::warps, 32),
                             Sums{lists});
        return;
    }
#endif
    using Range = Kokkos::RangePolicy<ExecSpace>;
    const auto start = out.start;
    const auto face = out.face;
    if (sort)
        Kokkos::parallel_for(
            "tet_mesh::cell_sort", Range(exec, 0, n), KOKKOS_LAMBDA(int i) {
                if (all || marked(i) == 2) sort_list(face, other, owner, neighbour, i, start(i), start(i + 1));
            });
    Kokkos::parallel_for("tet_mesh::cell_sums", Range(exec, 0, n), KOKKOS_LAMBDA(int i) { lists.sum(i); });
}
// The same in the arithmetic `rounded` picks (Rounded, else Fused), dispatching compile-time on tangent_centroids.
template <int D, class ExecSpace, class X, class Faces, class Others, class Marks, class Renumber>
void sort_and_sum(const ExecSpace& exec, const X& x, const exact_predicates::BoxN<D>& box, const Faces& geometry,
                  const CellFaces<typename ExecSpace::memory_space, D>& out,
                  const Kokkos::View<const int*, typename ExecSpace::memory_space>& old_start,
                  const Kokkos::View<const int*, typename ExecSpace::memory_space>& old_face, const Renumber& renumber,
                  const Kokkos::View<const int*, typename ExecSpace::memory_space>& owner,
                  const Kokkos::View<const int*, typename ExecSpace::memory_space>& neighbour, const Others& other,
                  const Marks& marked, bool all, bool sort, bool rounded, bool owner_bit = false) {
    if constexpr (D == 3 && has_tangent_centroids<Faces>::value) {
        if (geometry_uses_tangent(geometry)) {
            if (rounded)
                sort_and_sum_as<D, Rounded, true>(exec, x, box, geometry, out, old_start, old_face, renumber, owner,
                                                  neighbour, other, marked, all, sort, owner_bit);
            else
                sort_and_sum_as<D, Fused, true>(exec, x, box, geometry, out, old_start, old_face, renumber, owner,
                                                neighbour, other, marked, all, sort, owner_bit);
            return;
        }
    }
    if (rounded)
        sort_and_sum_as<D, Rounded, false>(exec, x, box, geometry, out, old_start, old_face, renumber, owner, neighbour,
                                           other, marked, all, sort, owner_bit);
    else
        sort_and_sum_as<D, Fused, false>(exec, x, box, geometry, out, old_start, old_face, renumber, owner, neighbour,
                                         other, marked, all, sort, owner_bit);
}

}  // namespace detail

// 3. The cell face lists, volumes and centroids from the faces (owner, neighbour) and their geometry (Geometry or FaceGeometry),
// D = 2 or 3, x the positions the geometry came from; `scratch` holds cells_scratch_bytes(faces) bytes. Grows out.face when needed.
// With `bit`, the neighbour's entry of each face carries not_owned.
// One pass appends each face to both cells' lists; each cell then sorts its list by the other particle's id and sums its
// pyramids in that order (detail::sort_and_sum): the same sums as faces(), in fixed order.
// Used by: Mesh::update_cells (full path).
template <class ExecSpace, class X, int D, class Faces>
void cells(const ExecSpace& exec, const X& x, const exact_predicates::BoxN<D>& box,
           const Kokkos::View<const int*, typename ExecSpace::memory_space>& owner,
           const Kokkos::View<const int*, typename ExecSpace::memory_space>& neighbour, const Faces& geometry,
           CellFaces<typename ExecSpace::memory_space, D>& out, char* scratch, bool bit = false, bool rounded = false) {
    using Memory = typename ExecSpace::memory_space;
    using Range = Kokkos::RangePolicy<ExecSpace>;
    const int n = static_cast<int>(out.volume.extent(0)), faces = static_cast<int>(owner.extent(0));
    const int side = bit ? not_owned : 0;
    if (static_cast<int>(out.face.extent(0)) < 2 * faces)
        Kokkos::realloc(Kokkos::WithoutInitializing, out.face, 2 * faces + faces / 16);
    const Kokkos::View<int*, Memory, Kokkos::MemoryTraits<Kokkos::Unmanaged>> other(reinterpret_cast<int*>(scratch),
                                                                                    2 * faces);
    const auto start = out.start, cursor = out.cursor, face = out.face;
    Kokkos::deep_copy(exec, start, 0);
    Kokkos::parallel_for(
        "tet_mesh::cell_face_counts", Range(exec, 0, faces), KOKKOS_LAMBDA(int f) {
            Kokkos::atomic_inc(&start(owner(f)));
            Kokkos::atomic_inc(&start(neighbour(f)));
        });
    scan_starts(exec, out.start, n, out.scan_temp);
    Kokkos::deep_copy(exec, Kokkos::subview(cursor, std::make_pair(0, n)),
                      Kokkos::subview(start, std::make_pair(0, n)));
    Kokkos::parallel_for(
        "tet_mesh::cell_face_fill", Range(exec, 0, faces), KOKKOS_LAMBDA(int f) {
            const int o = owner(f), j = neighbour(f);
            const int at_owner = Kokkos::atomic_fetch_inc(&cursor(o)),
                      at_neighbour = Kokkos::atomic_fetch_inc(&cursor(j));
            face(at_owner) = f;
            face(at_neighbour) = f | side;
        });
    detail::sort_and_sum<D>(exec, x, box, geometry, out, {}, {}, Kokkos::View<const int*, Memory>(), owner, neighbour,
                            other, Kokkos::View<const char*, Memory, Kokkos::MemoryTraits<Kokkos::Unmanaged>>(), true,
                            true, rounded, bit);
}

// Bytes of scratch cells_incremental needs after the renumbering table.
inline std::size_t incremental_scratch_bytes(int n, int old_faces, int faces) {
    return sizeof(int) * (static_cast<std::size_t>(n) + 1 + 2 * static_cast<std::size_t>(old_faces) +
                          2 * static_cast<std::size_t>(faces)) +
           n;
}

namespace detail {

// The scratch of incremental lists: the old lists, the sort keys, the marks.
template <class Memory>
struct IncrementalLists {
    using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    using Ints = Kokkos::View<int*, Memory, Unmanaged>;
    Ints old_start, old_face, other;
    Kokkos::View<char*, Memory, Unmanaged> marked;
};

// Sets up in `at` (incremental_scratch_bytes(n, old_faces, faces) bytes): copies
// the old lists, clears the marks, makes room for the new lists.
template <class ExecSpace, int D>
IncrementalLists<typename ExecSpace::memory_space> begin_incremental(
    const ExecSpace& exec, int* at, int n, int old_faces, int faces,
    CellFaces<typename ExecSpace::memory_space, D>& out) {
    using Memory = typename ExecSpace::memory_space;
    using Lists = IncrementalLists<Memory>;
    IncrementalLists<Memory> l;
    l.old_start = typename Lists::Ints(at, n + 1);
    at += n + 1;
    l.old_face = typename Lists::Ints(at, 2 * old_faces);
    at += 2 * old_faces;
    l.other = typename Lists::Ints(at, 2 * faces);
    at += 2 * faces;
    l.marked = Kokkos::View<char*, Memory, typename Lists::Unmanaged>(reinterpret_cast<char*>(at), n);
    Kokkos::deep_copy(exec, l.old_start, Kokkos::View<const int*, Memory>(out.start));
    Kokkos::deep_copy(exec, l.old_face, Kokkos::subview(out.face, std::make_pair(0, 2 * old_faces)));
    Kokkos::deep_copy(exec, l.marked, char(0));
    if (static_cast<int>(out.face.extent(0)) < 2 * faces)
        Kokkos::realloc(Kokkos::WithoutInitializing, out.face, 2 * faces + faces / 16);
    return l;
}

// The lists and sums from the old lists, D = 2 or 3; l.marked is set for every cell that may have lost or gained a face;
// renumber(f) is the new number of old face f (-1: none), and ~f in dirty[0, dirty_count) names each new face without one once.
// With `bit`, new faces get not_owned in the neighbour's entry; kept entries keep theirs.
template <int D, class ExecSpace, class X, class Faces, class Renumber, class Dirty>
void finish_incremental(const ExecSpace& exec, const X& x, const exact_predicates::BoxN<D>& box,
                        const Kokkos::View<const int*, typename ExecSpace::memory_space>& owner,
                        const Kokkos::View<const int*, typename ExecSpace::memory_space>& neighbour,
                        const Faces& geometry, CellFaces<typename ExecSpace::memory_space, D>& out,
                        const Renumber& renumber, const Dirty& dirty, int dirty_count,
                        const IncrementalLists<typename ExecSpace::memory_space>& lists, bool bit = false,
                        bool rounded = false) {
    using Memory = typename ExecSpace::memory_space;
    using Range = Kokkos::RangePolicy<ExecSpace>;
    using Unmanaged = Kokkos::MemoryTraits<Kokkos::Unmanaged>;
    const int n = static_cast<int>(out.volume.extent(0));
    const auto old_start = lists.old_start, old_face = lists.old_face, other = lists.other;
    const auto marked = lists.marked;
    const auto start = out.start, cursor = out.cursor, face = out.face;
    const int side = bit ? not_owned : 0;
    // The counts in `start`: the marked cells' kept entries (fresh ones below), the others' old lists; 0 at n.
    Kokkos::parallel_for(
        "tet_mesh::marked_counts", Range(exec, 0, n + 1), KOKKOS_LAMBDA(int i) {
            if (i == n) start(i) = 0;
            if (i == n || !marked(i)) {
                if (i < n) start(i) = old_start(i + 1) - old_start(i);
                return;
            }
            int kept = 0;
            for (int a = old_start(i); a < old_start(i + 1); ++a) kept += renumber(list_face(old_face(a))) >= 0;
            start(i) = kept;
        });
    Kokkos::parallel_for(
        "tet_mesh::fresh_counts", Range(exec, 0, dirty_count), KOKKOS_LAMBDA(int s) {
            if (dirty(s) >= 0) return;
            const int f = ~dirty(s);
            Kokkos::atomic_inc(&start(owner(f)));
            Kokkos::atomic_inc(&start(neighbour(f)));
        });
    scan_starts(exec, out.start, n, out.scan_temp);
    Kokkos::parallel_for(
        "tet_mesh::marked_fill", Range(exec, 0, n), KOKKOS_LAMBDA(int i) {
            if (!marked(i)) return;
            int to = start(i);
            for (int a = old_start(i); a < old_start(i + 1); ++a) {
                const int f = renumber(list_face(old_face(a)));
                if (f >= 0) face(to++) = f | (old_face(a) & not_owned);
            }
            cursor(i) = to;
        });
    Kokkos::parallel_for(
        "tet_mesh::fresh_fill", Range(exec, 0, dirty_count), KOKKOS_LAMBDA(int s) {
            if (dirty(s) >= 0) return;
            const int f = ~dirty(s);
            const int o = owner(f), j = neighbour(f);
            face(Kokkos::atomic_fetch_inc(&cursor(o))) = f;
            face(Kokkos::atomic_fetch_inc(&cursor(j))) = f | side;
            marked(o) = 2;
            marked(j) = 2;
        });
    sort_and_sum<D>(exec, x, box, geometry, out, old_start, old_face, renumber, owner, neighbour, other,
                    Kokkos::View<const char*, Memory, Unmanaged>(marked), false, true, rounded, bit);
}

}  // namespace detail

// 3'. cells() after a repair, from the last step's lists, bit for bit the same: only cells with a corner of a
// tetrahedron created by a flip (list `created`) can change faces; the others renumber (`renumber`) and sum again.
// Used by: Mesh<3>::update_cells (when few entries were touched).
template <class ExecSpace, class X, class Faces>
void cells_incremental(const ExecSpace& exec, const X& x, const Box& box,
                       const Kokkos::View<const int*, typename ExecSpace::memory_space>& owner,
                       const Kokkos::View<const int*, typename ExecSpace::memory_space>& neighbour,
                       const Mesh<typename ExecSpace::memory_space>& mesh,
                       const Kokkos::View<const char*, typename ExecSpace::memory_space>& alive,
                       const Kokkos::View<const int*, typename ExecSpace::memory_space>& created,
                       const FaceRings<typename ExecSpace::memory_space>& rings, const Faces& geometry,
                       CellFaces<typename ExecSpace::memory_space, 3>& out, char* scratch, bool bit = false,
                       bool rounded = false, char* lists_scratch = nullptr) {
    using Range = Kokkos::RangePolicy<ExecSpace>;
    const int n = static_cast<int>(out.volume.extent(0)), faces = static_cast<int>(owner.extent(0));
    const int old_faces = rings.renumbered;
    // After the renumbering and the dirty list (in the spare pool, update_face_rings), or in external `lists_scratch`.
    int* const lists_base = lists_scratch ? reinterpret_cast<int*>(lists_scratch)
                                          : reinterpret_cast<int*>(scratch) + rings.kept_ints;
    const auto lists = detail::begin_incremental<ExecSpace, 3>(exec, lists_base, n, old_faces, faces, out);
    const auto marked = lists.marked;
    const auto vertex = mesh.vertex;
    Kokkos::parallel_for(
        "tet_mesh::mark_cells", Range(exec, 0, created.extent(0)), KOKKOS_LAMBDA(int s) {
            const int t = created(s);
            if (!alive(t)) return;
            for (int c = 0; c < 4; ++c) marked(vertex(t, c)) = 1;
        });
    detail::finish_incremental<3>(exec, x, box, owner, neighbour, geometry, out, rings.renumber, rings.dirty,
                                  rings.dirty_count, lists, bit, rounded);
}

}  // namespace tet_mesh
