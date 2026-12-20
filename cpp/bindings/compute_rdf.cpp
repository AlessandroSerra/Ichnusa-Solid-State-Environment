#include <memory>
#include <span>
#include <utility>

#include "../analysis/compute_rdf.hpp"
#include "compute_rdf.hpp"
#include "nanobind/nanobind.h"
#include "numpy_bindings.hpp"

namespace nb = nanobind;
namespace analysis = isse::analysis;

namespace {

using isse::bindings::utils::ArrayOutput;
using isse::bindings::utils::CellInput;
using isse::bindings::utils::make_buffer_owner;
using isse::bindings::utils::MatrixOutput;
using isse::bindings::utils::PositionsBatchInput;
using isse::bindings::utils::require_numpy_input;

nb::tuple numpy_to_buffer(const PositionsBatchInput &positions,
                          const CellInput &cell, const CellInput &cell_inv,
                          const bool is_orthorhombic, double r_max,
                          std::size_t n_bins, std::size_t n_threads) {

  std::size_t n_frames = positions.shape(0);
  std::span<const double> positions_view(positions.data(), positions.size());
  std::span<const double, 9> cell_view(cell.data(), cell.size());
  std::span<const double, 9> cell_inv_view(cell_inv.data(), cell_inv.size());

  auto output =
      std::make_unique<analysis::RdfHistogramResult>(analysis::compute_rdf(
          positions_view, cell_view, cell_inv_view, is_orthorhombic, r_max,
          n_bins, n_frames, n_threads));

  auto *bin_centers = output->bin_centers.data();
  auto *frame_rdf = output->frame_rdf.data();
  auto owner = make_buffer_owner(std::move(output));
  return nb::make_tuple(ArrayOutput(bin_centers, {n_bins}, owner),
                        MatrixOutput(frame_rdf, {n_frames, n_bins}, owner));
}

} // namespace

void isse::bindings::bind_compute_rdf(nb::module_ &m) {
  const nb::object ndarray_type = nb::module_::import_("numpy").attr("ndarray");
  m.def(
      "compute_rdf",
      [ndarray_type](nb::handle positions, nb::handle reduced_cell,
                     nb::handle reduced_cell_inv, bool is_orthorhombic,
                     double r_max, std::size_t n_bins, std::size_t n_threads) {
        const auto batch =
            require_numpy_input<PositionsBatchInput>(positions, ndarray_type);
        const auto cell =
            require_numpy_input<CellInput>(reduced_cell, ndarray_type);
        const auto cell_inv =
            require_numpy_input<CellInput>(reduced_cell_inv, ndarray_type);

        return numpy_to_buffer(batch, cell, cell_inv, is_orthorhombic, r_max,
                               n_bins, n_threads);
      },
      nb::arg("positions"), nb::arg("cell"), nb::arg("cell_inv"),
      nb::arg("is_orthorhombic"), nb::arg("r_max"), nb::arg("n_bins"),
      nb::arg("n_threads") = 1);
}
