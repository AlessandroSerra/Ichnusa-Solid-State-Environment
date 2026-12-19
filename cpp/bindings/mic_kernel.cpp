#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>

#include <nanobind/ndarray.h>

#include "../helpers/mic_kernel.hpp"
#include "mic_kernel.hpp"

namespace nb = nanobind;
namespace geometry = isse::geometry;

namespace {

using VectorInput = nb::ndarray<nb::numpy, const double, nb::shape<3>,
                                nb::device::cpu, nb::c_contig>;

using CellInput = nb::ndarray<nb::numpy, const double, nb::shape<3, 3>,
                              nb::device::cpu, nb::c_contig>;

using VectorOutput =
    nb::ndarray<nb::numpy, double, nb::shape<3>, nb::device::cpu, nb::c_contig>;

using PositionsInput = nb::ndarray<nb::numpy, const double, nb::shape<-1, 3>,
                                   nb::device::cpu, nb::c_contig>;
using DistancesOutput =
    nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::device::cpu, nb::c_contig>;

using DisplacementsOutput =
    nb::ndarray<nb::numpy, double, nb::ndim<3>, nb::device::cpu, nb::c_contig>;

template <typename Array>
Array require_numpy_input(nb::handle value, nb::handle ndarray_type) {
  Array array;
  if (!PyObject_TypeCheck(
          value.ptr(), reinterpret_cast<PyTypeObject *>(ndarray_type.ptr())) ||
      !nb::try_cast(value, array, false)) {
    throw nb::type_error(
        "Expected a C-contiguous float64 NumPy array with the required shape");
  }
  if (reinterpret_cast<std::uintptr_t>(array.data()) % alignof(double) != 0) {
    throw nb::type_error("Expected a NumPy array aligned for float64 access");
  }
  return array;
}

VectorOutput numpy_to_buffer(const VectorInput &vector, const CellInput &cell,
                             const CellInput &cell_inv,
                             const bool &is_orthorhombic) {

  std::span<const double, 3> vector_view{vector.data(), 3};
  std::span<const double, 9> cell_view{cell.data(), 9};
  std::span<const double, 9> cell_inv_view{cell_inv.data(), 9};

  auto output = std::make_unique<std::array<double, 3>>(
      geometry::minimum_image_displacement(vector_view, cell_view,
                                           cell_inv_view, is_orthorhombic));
  nb::capsule owner(output.get(), [](void *ptr) noexcept {
    delete static_cast<std::array<double, 3> *>(ptr);
  });
  auto *buffer = output.release();
  return VectorOutput(buffer->data(), {3}, owner);
}

DistancesOutput pairwise_distances(const PositionsInput &positions,
                                   const CellInput &cell,
                                   const CellInput &cell_inv,
                                   bool is_orthorhombic) {
  const std::size_t n = positions.shape(0);
  constexpr auto max_elements =
      std::numeric_limits<std::size_t>::max() / sizeof(double);
  if (n != 0 && n > max_elements / n) {
    throw std::overflow_error("The pairwise distance matrix is too large");
  }
  auto output = std::make_unique_for_overwrite<double[]>(n * n);
  geometry::pairwise_distances(
      std::span<const double>{positions.data(), positions.size()},
      std::span<const double, 9>{cell.data(), 9},
      std::span<const double, 9>{cell_inv.data(), 9}, is_orthorhombic,
      std::span<double>{output.get(), n * n});
  nb::capsule owner(output.get(), [](void *ptr) noexcept {
    delete[] static_cast<double *>(ptr);
  });
  return DistancesOutput(output.release(), {n, n}, owner);
}

DisplacementsOutput pairwise_displacements(const PositionsInput &positions,
                                           const CellInput &cell,
                                           const CellInput &cell_inv,
                                           bool is_orthorhombic) {
  const std::size_t n = positions.shape(0);
  constexpr auto max_elements =
      std::numeric_limits<std::size_t>::max() / sizeof(double);
  if (n != 0 && n > max_elements / n / 3) {
    throw std::overflow_error("The pairwise displacement matrix is too large");
  }
  auto output = std::make_unique_for_overwrite<double[]>(n * n * 3);
  geometry::pairwise_displacements(
      std::span<const double>{positions.data(), positions.size()},
      std::span<const double, 9>{cell.data(), 9},
      std::span<const double, 9>{cell_inv.data(), 9}, is_orthorhombic,
      std::span<double>{output.get(), n * n * 3});
  nb::capsule owner(output.get(), [](void *ptr) noexcept {
    delete[] static_cast<double *>(ptr);
  });
  return DisplacementsOutput(output.release(), {n, n, 3}, owner);
}

} // namespace

void isse::bindings::bind_mic_kernel(nb::module_ &m) {
  const nb::object ndarray_type = nb::module_::import_("numpy").attr("ndarray");
  m.def(
      "minimum_image_displacement",
      [ndarray_type](nb::handle delta_cart, nb::handle reduced_cell,
                     nb::handle reduced_cell_inv, bool is_orthorhombic) {
        const auto vector =
            require_numpy_input<VectorInput>(delta_cart, ndarray_type);
        const auto cell =
            require_numpy_input<CellInput>(reduced_cell, ndarray_type);
        const auto cell_inv =
            require_numpy_input<CellInput>(reduced_cell_inv, ndarray_type);
        return numpy_to_buffer(vector, cell, cell_inv, is_orthorhombic);
      },
      nb::arg("delta_cart"), nb::arg("reduced_cell"),
      nb::arg("reduced_cell_inv"), nb::arg("is_orthorhombic"));
  m.def(
      "pairwise_mic_distances",
      [ndarray_type](nb::handle positions, nb::handle reduced_cell,
                     nb::handle reduced_cell_inv, bool is_orthorhombic) {
        return pairwise_distances(
            require_numpy_input<PositionsInput>(positions, ndarray_type),
            require_numpy_input<CellInput>(reduced_cell, ndarray_type),
            require_numpy_input<CellInput>(reduced_cell_inv, ndarray_type),
            is_orthorhombic);
      },
      nb::arg("positions"), nb::arg("reduced_cell"),
      nb::arg("reduced_cell_inv"), nb::arg("is_orthorhombic"));
  m.def(
      "pairwise_mic_displacements",
      [ndarray_type](nb::handle positions, nb::handle reduced_cell,
                     nb::handle reduced_cell_inv, bool is_orthorhombic) {
        return pairwise_displacements(
            require_numpy_input<PositionsInput>(positions, ndarray_type),
            require_numpy_input<CellInput>(reduced_cell, ndarray_type),
            require_numpy_input<CellInput>(reduced_cell_inv, ndarray_type),
            is_orthorhombic);
      },
      nb::arg("positions"), nb::arg("reduced_cell"),
      nb::arg("reduced_cell_inv"), nb::arg("is_orthorhombic"));
}
