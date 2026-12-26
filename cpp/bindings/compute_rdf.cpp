#include <array>
#include <cstddef>
#include <cstdint>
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

using SpeciesInput = nb::ndarray<nb::numpy, const std::int64_t, nb::ndim<1>,
                                 nb::device::cpu, nb::c_contig>;

using PairMatrixInput = nb::ndarray<nb::numpy, const std::int64_t, nb::ndim<2>,
                                    nb::device::cpu, nb::c_contig>;

using PartialRdfOutput =
    nb::ndarray<nb::numpy, double, nb::ndim<3>, nb::device::cpu, nb::c_contig>;

// Convert the native RDF result into NumPy arrays,
// transferring ownership without copying the underlying buffers.
template <typename RdfOutput, std::size_t Rank>
nb::tuple rdf_to_numpy(std::unique_ptr<analysis::RdfHistogramResult> output,
                       const std::array<std::size_t, Rank> &shape) {

  const auto n_bins = output->bin_centers.size();
  auto *centers = output->bin_centers.data();
  auto *rdf = output->frame_rdf.data();
  auto owner = make_buffer_owner(std::move(output));

  return nb::make_tuple(ArrayOutput(centers, {n_bins}, owner),
                        RdfOutput(rdf, Rank, shape.data(), owner));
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

        const auto n_frames = batch.shape(0);
        std::span<const double> positions_view(batch.data(), batch.size());
        std::span<const double, 9> cell_view(cell.data(), cell.size());
        std::span<const double, 9> cell_inv_view(cell_inv.data(),
                                                 cell_inv.size());

        std::unique_ptr<analysis::RdfHistogramResult> output;
        // Release the GIL during native computation.
        {
          nb::gil_scoped_release release;

          output = std::make_unique<analysis::RdfHistogramResult>(
              analysis::compute_rdf(positions_view, cell_view, cell_inv_view,
                                    is_orthorhombic, r_max, n_bins, n_frames,
                                    n_threads));
        }
        return rdf_to_numpy<MatrixOutput>(
            std::move(output), std::array<std::size_t, 2>{n_frames, n_bins});
      },
      nb::arg("positions"), nb::arg("cell"), nb::arg("cell_inv"),
      nb::arg("is_orthorhombic"), nb::arg("r_max"), nb::arg("n_bins"),
      nb::arg("n_threads") = 1);

  m.def(
      "compute_partial_rdf",
      [ndarray_type](nb::handle positions, nb::handle reduced_cell,
                     nb::handle reduced_cell_inv, bool is_orthorhombic,
                     double r_max, std::size_t n_bins, nb::handle species_ids,
                     nb::handle pair_matrix, std::size_t n_species,
                     std::size_t n_pairs, std::size_t n_threads) {
        const auto batch =
            require_numpy_input<PositionsBatchInput>(positions, ndarray_type);
        const auto cell =
            require_numpy_input<CellInput>(reduced_cell, ndarray_type);
        const auto cell_inv =
            require_numpy_input<CellInput>(reduced_cell_inv, ndarray_type);
        const auto ids =
            require_numpy_input<SpeciesInput>(species_ids, ndarray_type);
        const auto pairs =
            require_numpy_input<PairMatrixInput>(pair_matrix, ndarray_type);

        if (pairs.shape(0) != n_species || pairs.shape(1) != n_species) {
          throw nb::value_error(
              "pair_matrix must have shape (n_species, n_species)");
        }

        const auto n_frames = batch.shape(0);
        std::span<const double> positions_view(batch.data(), batch.size());
        std::span<const double, 9> cell_view(cell.data(), cell.size());
        std::span<const double, 9> cell_inv_view(cell_inv.data(),
                                                 cell_inv.size());

        std::span<const std::int64_t> ids_view(ids.data(), ids.size());
        std::span<const std::int64_t> pairs_view(pairs.data(), pairs.size());
        std::unique_ptr<analysis::RdfHistogramResult> output;

        // Release the GIL during native computation.
        {
          nb::gil_scoped_release release;

          output = std::make_unique<analysis::RdfHistogramResult>(
              analysis::compute_partial_rdf(
                  positions_view, cell_view, cell_inv_view, is_orthorhombic,
                  r_max, n_bins, n_frames, ids_view, pairs_view, n_species,
                  n_pairs, n_threads));
        }
        return rdf_to_numpy<PartialRdfOutput>(
            std::move(output),
            std::array<std::size_t, 3>{n_frames, n_pairs, n_bins});
      },
      nb::arg("positions"), nb::arg("cell"), nb::arg("cell_inv"),
      nb::arg("is_orthorhombic"), nb::arg("r_max"), nb::arg("n_bins"),
      nb::arg("species_ids"), nb::arg("pair_matrix"), nb::arg("n_species"),
      nb::arg("n_pairs"), nb::arg("n_threads") = 1);
}
