#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>

#include "../helpers/mic_kernel.hpp"
#include "mic_kernel.hpp"
#include "numpy_bindings.hpp"

namespace nb = nanobind;
namespace geometry = isse::geometry;

namespace {

using isse::bindings::utils::CellInput;
using isse::bindings::utils::DisplacementsOutput;
using isse::bindings::utils::make_buffer_owner;
using isse::bindings::utils::MatrixOutput;
using isse::bindings::utils::PositionsInput;
using isse::bindings::utils::PositionsOutput;
using isse::bindings::utils::require_numpy_input;
using isse::bindings::utils::VectorInput;
using isse::bindings::utils::VectorOutput;

MatrixOutput pairwise_distances(const PositionsInput &positions,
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

  const std::span<const double> positions_view{positions.data(),
                                               positions.size()};
  const std::span<const double, 9> cell_view{cell.data(), 9};
  const std::span<const double, 9> cell_inv_view{cell_inv.data(), 9};
  const std::span<double> output_view{output.get(), n * n};
  {
    nb::gil_scoped_release release;
    geometry::pairwise_distances(positions_view, cell_view, cell_inv_view,
                                 is_orthorhombic, output_view);
  }

  auto *data = output.get();
  auto owner = make_buffer_owner(std::move(output));
  return MatrixOutput(data, {n, n}, owner);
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

  const std::span<const double> positions_view{positions.data(),
                                               positions.size()};
  const std::span<const double, 9> cell_view{cell.data(), 9};
  const std::span<const double, 9> cell_inv_view{cell_inv.data(), 9};
  const std::span<double> output_view{output.get(), n * n * 3};
  {
    nb::gil_scoped_release release;
    geometry::pairwise_displacements(positions_view, cell_view, cell_inv_view,
                                     is_orthorhombic, output_view);
  }

  auto *data = output.get();
  auto owner = make_buffer_owner(std::move(output));
  return DisplacementsOutput(data, {n, n, 3}, owner);
}

PositionsOutput minimum_image_displacements(const PositionsInput &displacements,
                                            const CellInput &cell,
                                            const CellInput &cell_inv,
                                            bool is_orthorhombic) {
  const std::size_t m = displacements.shape(0);
  const std::size_t size = m * 3;
  auto output = std::make_unique_for_overwrite<double[]>(size);

  const std::span<const double> displacements_view{displacements.data(),
                                                   displacements.size()};
  const std::span<const double, 9> cell_view{cell.data(), 9};
  const std::span<const double, 9> cell_inv_view{cell_inv.data(), 9};
  const std::span<double> output_view{output.get(), size};
  {
    nb::gil_scoped_release release;
    geometry::minimum_image_displacements(displacements_view, cell_view,
                                          cell_inv_view, is_orthorhombic,
                                          output_view);
  }

  auto *data = output.get();
  auto owner = make_buffer_owner(std::move(output));
  return PositionsOutput(data, {m, 3}, owner);
}

} // namespace

void isse::bindings::bind_mic_kernel(nb::module_ &m) {
  const nb::object ndarray_type = nb::module_::import_("numpy").attr("ndarray");
  m.def(
      "mic_pairwise_distances",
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
      "mic_pairwise_displacements",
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
  m.def(
      "mic_displacements",
      [ndarray_type](nb::handle displacements, nb::handle reduced_cell,
                     nb::handle reduced_cell_inv, bool is_orthorhombic) {
        return minimum_image_displacements(
            require_numpy_input<PositionsInput>(displacements, ndarray_type),
            require_numpy_input<CellInput>(reduced_cell, ndarray_type),
            require_numpy_input<CellInput>(reduced_cell_inv, ndarray_type),
            is_orthorhombic);
      },
      nb::arg("displacements"), nb::arg("reduced_cell"),
      nb::arg("reduced_cell_inv"), nb::arg("is_orthorhombic"));
}
