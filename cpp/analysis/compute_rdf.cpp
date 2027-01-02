#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <numbers>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

#include "../helpers/mic_kernel.hpp"
#include "compute_rdf.hpp"

namespace isse::analysis {

double norm_squared(const std::array<double, 3> &vector) {
  double norm_sq = 0.0;
  for (auto &x : vector) {
    norm_sq += x * x;
  }
  return norm_sq;
}

double cell_volume(std::span<const double, 9> m) {
  const double a00 = m[0], a01 = m[1], a02 = m[2];
  const double a10 = m[3], a11 = m[4], a12 = m[5];
  const double a20 = m[6], a21 = m[7], a22 = m[8];

  return std::abs(a00 * (a11 * a22 - a12 * a21) -
                  a01 * (a10 * a22 - a12 * a20) +
                  a02 * (a10 * a21 - a11 * a20));
}

namespace {

void normalize_counts(std::span<double> counts, double pair_density,
                      double dr) {
  const double shell_factor = (4.0 / 3.0) * std::numbers::pi * dr;

  for (std::size_t bin = 0; bin < counts.size(); ++bin) {
    const double inner = static_cast<double>(bin) * dr;
    const double outer = (static_cast<double>(bin) + 1.0) * dr;
    const double shell_volume =
        shell_factor * (outer * outer + outer * inner + inner * inner);
    const double normalization = pair_density * shell_volume;
    counts[bin] = normalization > 0.0 ? counts[bin] / normalization : 0.0;
  }
}

template <typename AddPair>
void visit_rdf_pairs(std::span<const double> positions,
                     std::span<const double, 9> reduced_cell,
                     std::span<const double, 9> reduced_cell_inv,
                     bool is_orthorhombic, double r_max, std::size_t n_bins,
                     AddPair add_pair) {
  const double dr = r_max / static_cast<double>(n_bins);
  const double r_max_sq = r_max * r_max;
  std::size_t n = positions.size() / 3;
  std::array<double, 3> delta_cart;

  for (std::size_t i = 0; i < n; ++i) {
    for (std::size_t j = i + 1; j < n; j++) {
      for (std::size_t k = 0; k < 3; ++k) {
        delta_cart[k] = positions[3 * i + k] - positions[3 * j + k];
      }
      const auto delta_cart_mic = geometry::minimum_image_displacement(
          delta_cart, reduced_cell, reduced_cell_inv, is_orthorhombic);

      const double delta_cart_mic_sq = norm_squared(delta_cart_mic);
      if (delta_cart_mic_sq < r_max_sq) {
        const auto bin =
            static_cast<std::size_t>(std::sqrt(delta_cart_mic_sq) / dr);
        add_pair(i, j, std::min(bin, n_bins - 1));
      }
    }
  }
}

template <typename Job>
void run_frame_jobs(std::size_t n_frames, std::size_t n_threads, Job job) {
  if (n_threads == 0) {
    throw std::invalid_argument("n_threads must be positive");
  }
  n_threads = std::min(n_threads, n_frames);
  if (n_threads == 1) {
    job(0, n_frames);
    return;
  }

  const std::size_t frame_batches = n_frames / n_threads;
  const std::size_t frame_batches_residual = n_frames % n_threads;
  // Error slots must outlive the workers, including during stack unwinding.
  std::vector<std::exception_ptr> errors(n_threads);
  std::vector<std::jthread> threads;
  threads.reserve(n_threads);

  std::size_t begin = 0;

  for (std::size_t k = 0; k < n_threads; ++k) {

    const std::size_t end =
        begin + frame_batches + (k < frame_batches_residual ? 1 : 0);
    threads.emplace_back([job, begin, end, k, &errors]() mutable {
      try {
        job(begin, end);
      } catch (...) {
        errors[k] = std::current_exception();
      }
    });
    begin = end;
  }

  for (auto &t : threads) {
    t.join();
  }
  for (const auto &error : errors) {
    if (error) {
      std::rethrow_exception(error);
    }
  }
}

RdfHistogramResult make_rdf_result(std::size_t n_frames, std::size_t n_pairs,
                                   std::size_t n_bins, double r_max) {
  RdfHistogramResult results;
  if (n_bins > results.frame_rdf.max_size() / n_frames / n_pairs) {
    throw std::length_error("RDF histogram exceeds the maximum buffer size");
  }
  results.frame_rdf.resize(n_frames * n_pairs * n_bins, 0.0);
  results.bin_centers.resize(n_bins);
  const double dr = r_max / static_cast<double>(n_bins);
  for (std::size_t i = 0; i < n_bins; ++i) {
    results.bin_centers[i] = (static_cast<double>(i) + 0.5) * dr;
  }
  return results;
}

std::size_t validate_rdf_batch(std::span<const double> positions, double r_max,
                               std::size_t n_bins, std::size_t n_frames) {
  if (n_frames == 0) {
    throw std::invalid_argument("Unable to compute RDF with no frames");
  }
  if (n_bins == 0) {
    throw std::invalid_argument("Unable to compute RDF with no bins");
  }
  if (!std::isfinite(r_max) || r_max <= 0.0) {
    throw std::invalid_argument(
        "Unable to compute RDF, r_max must be finite and positive");
  }

  const std::size_t n_atoms = positions.size() / n_frames / 3;
  if (n_atoms <= 1) {
    throw std::invalid_argument(
        "Unable to compute RDF with less than two atoms");
  }
  if (!std::ranges::all_of(positions,
                           [](double value) { return std::isfinite(value); })) {
    throw std::invalid_argument("RDF positions must be finite");
  }

  return n_atoms;
}

} // namespace

void normalize_rdf(std::span<double> counts, std::size_t n_atoms, double dr,
                   std::span<const double, 9> reduced_cell) {
  const double n = static_cast<double>(n_atoms);
  normalize_counts(counts, n * (n - 1.0) / cell_volume(reduced_cell), dr);
}

void histogram_rdf(std::span<const double> positions,
                   std::span<const double, 9> reduced_cell,
                   std::span<const double, 9> reduced_cell_inv,
                   bool is_orthorhombic, double r_max, std::size_t n_bins,
                   std::span<double> &counts) {
  visit_rdf_pairs(positions, reduced_cell, reduced_cell_inv, is_orthorhombic,
                  r_max, n_bins,
                  [counts](std::size_t, std::size_t, std::size_t bin) {
                    counts[bin] += 2.0;
                  });
}

RdfHistogramResult compute_rdf(std::span<const double> positions,
                               std::span<const double, 9> reduced_cell,
                               std::span<const double, 9> reduced_cell_inv,
                               bool is_orthorhombic, double r_max,
                               std::size_t n_bins, std::size_t n_frames,
                               std::size_t n_threads) {

  const auto n_atoms = validate_rdf_batch(positions, r_max, n_bins, n_frames);
  auto results = make_rdf_result(n_frames, 1, n_bins, r_max);
  const double dr = r_max / static_cast<double>(n_bins);
  std::span<double> frame_rdf_view(results.frame_rdf);
  const std::size_t frame_size = n_atoms * 3;

  auto job = [n_bins, n_atoms, r_max, dr, frame_size, reduced_cell,
              reduced_cell_inv, is_orthorhombic, positions,
              frame_rdf_view](std::size_t begin, std::size_t end) {
    for (std::size_t i = begin; i < end; ++i) {
      std::span<double> counts_view =
          frame_rdf_view.subspan(i * n_bins, n_bins);
      histogram_rdf(positions.subspan(i * frame_size, frame_size), reduced_cell,
                    reduced_cell_inv, is_orthorhombic, r_max, n_bins,
                    counts_view);
      normalize_rdf(counts_view, n_atoms, dr, reduced_cell);
    }
  };

  run_frame_jobs(n_frames, n_threads, job);
  return results;
}

RdfHistogramResult compute_partial_rdf(
    std::span<const double> positions, std::span<const double, 9> reduced_cell,
    std::span<const double, 9> reduced_cell_inv, bool is_orthorhombic,
    double r_max, std::size_t n_bins, std::size_t n_frames,
    std::span<const std::int64_t> species_ids,
    std::span<const std::int64_t> pair_matrix, std::size_t n_species,
    std::size_t n_pairs, std::size_t n_threads) {
  const auto n_atoms = validate_rdf_batch(positions, r_max, n_bins, n_frames);
  if (species_ids.size() != n_atoms || n_species == 0 || n_species > n_atoms ||
      pair_matrix.size() / n_species != n_species ||
      pair_matrix.size() % n_species != 0 || n_pairs == 0 ||
      n_pairs > pair_matrix.size()) {
    throw std::invalid_argument("Invalid partial RDF dimensions");
  }

  std::vector<std::size_t> populations(n_species, 0);
  for (const auto id : species_ids) {
    if (id < 0 || static_cast<std::uint64_t>(id) >= n_species) {
      throw std::invalid_argument("Species ID is out of range");
    }
    ++populations[static_cast<std::size_t>(id)];
  }

  const double volume = cell_volume(reduced_cell);
  if (!std::isfinite(volume) || volume <= 0.0) {
    throw std::invalid_argument(
        "Partial RDF requires a finite, positive cell volume");
  }
  std::vector<double> pair_densities(n_pairs, -1.0);
  for (std::size_t a = 0; a < n_species; ++a) {
    for (std::size_t b = a; b < n_species; ++b) {
      const auto pair = pair_matrix[a * n_species + b];
      if (pair < -1 ||
          (pair >= 0 && static_cast<std::uint64_t>(pair) >= n_pairs) ||
          pair != pair_matrix[b * n_species + a]) {
        throw std::invalid_argument("Invalid partial RDF pair matrix");
      }
      if (pair == -1) {
        continue;
      }
      auto &density = pair_densities[static_cast<std::size_t>(pair)];
      if (density >= 0.0) {
        throw std::invalid_argument("Duplicate partial RDF slot");
      }
      const double na = static_cast<double>(populations[a]);
      const double nb = static_cast<double>(populations[b]);
      const double ordered_pairs = a == b ? na * (na - 1.0) : 2.0 * na * nb;
      density = ordered_pairs / volume;
    }
  }
  if (std::ranges::count(pair_densities, -1.0) != 0) {
    throw std::invalid_argument("Missing partial RDF slot");
  }

  auto results = make_rdf_result(n_frames, n_pairs, n_bins, r_max);
  const std::span<double> frame_rdf(results.frame_rdf);
  const std::size_t frame_size = n_atoms * 3;
  const std::size_t rdf_size = n_pairs * n_bins;
  const double dr = r_max / static_cast<double>(n_bins);
  run_frame_jobs(n_frames, n_threads, [&](std::size_t begin, std::size_t end) {
    for (std::size_t frame = begin; frame < end; ++frame) {
      const auto counts = frame_rdf.subspan(frame * rdf_size, rdf_size);
      visit_rdf_pairs(
          positions.subspan(frame * frame_size, frame_size), reduced_cell,
          reduced_cell_inv, is_orthorhombic, r_max, n_bins,
          [&](std::size_t i, std::size_t j, std::size_t bin) {
            const auto a = static_cast<std::size_t>(species_ids[i]);
            const auto b = static_cast<std::size_t>(species_ids[j]);
            const auto pair = pair_matrix[a * n_species + b];
            if (pair >= 0) {
              counts[static_cast<std::size_t>(pair) * n_bins + bin] += 2.0;
            }
          });
      for (std::size_t pair = 0; pair < n_pairs; ++pair) {
        normalize_counts(counts.subspan(pair * n_bins, n_bins),
                         pair_densities[pair], dr);
      }
    }
  });
  return results;
}

} // namespace isse::analysis
