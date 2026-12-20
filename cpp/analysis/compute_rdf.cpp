#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <numbers>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

#include "../helpers/mic_kernel.hpp"
#include "compute_rdf.hpp"

namespace geometry = isse::geometry;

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

void normalize_rdf(std::span<double> counts, std::size_t n_atoms, double dr,
                   std::span<const double, 9> reduced_cell) {

  const double n = static_cast<double>(n_atoms);
  const double pair_density = n * (n - 1.0) / cell_volume(reduced_cell);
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

void histogram_rdf(std::span<const double> positions,
                   std::span<const double, 9> reduced_cell,
                   std::span<const double, 9> reduced_cell_inv,
                   bool is_orthorhombic, double r_max, std::size_t n_bins,
                   std::span<double> &counts) {

  const double dr = r_max / n_bins;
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
        counts[std::min(bin, n_bins - 1)] += 2.0;
      }
    }
  }
}

RdfHistogramResult compute_rdf(std::span<const double> positions,
                               std::span<const double, 9> reduced_cell,
                               std::span<const double, 9> reduced_cell_inv,
                               bool is_orthorhombic, double r_max,
                               std::size_t n_bins, std::size_t n_frames,
                               std::size_t n_threads) {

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

  std::array<double, 3> min_cell_vector;
  std::ranges::copy(reduced_cell.subspan(0, 3), min_cell_vector.begin());
  const double r_lim = 0.5 * std::sqrt(norm_squared(min_cell_vector));

  if (r_max > r_lim) {
    std::cout << "Requested r_max=" << r_max << " exceeds cell limit, using "
              << r_lim << " instead\n";
    r_max = r_lim;
  }

  RdfHistogramResult results;
  if (n_bins > results.frame_rdf.max_size() / n_frames) {
    throw std::length_error("RDF histogram exceeds the maximum buffer size");
  }
  results.frame_rdf.resize(n_frames * n_bins, 0.0);
  results.bin_centers.resize(n_bins);

  const double dr = r_max / n_bins;
  for (std::size_t i = 0; i < n_bins; ++i) {
    results.bin_centers[i] = (static_cast<double>(i) + 0.5) * dr;
  }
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

  if (n_threads <= 0) {
    n_threads = 1;
    std::cout << "Number of threads must be positive, defaulting to 1\n";
  }
  if (n_threads > n_frames) {
    n_threads = n_frames;
    std::cout << "Unable to use more threads than frames, adjusted n_theads to "
              << n_frames
              << "\nRemember: from great power comes great responsibility";
  }
  if (n_threads == 1) {
    job(0, n_frames);
    return results;
  }

  const std::size_t frame_batches = n_frames / n_threads;
  const std::size_t frame_batches_residual = n_frames % n_threads;
  std::vector<std::jthread> threads;
  threads.reserve(n_threads);

  std::size_t begin = 0;

  for (std::size_t k = 0; k < n_threads; ++k) {

    const std::size_t end =
        begin + frame_batches + (k < frame_batches_residual ? 1 : 0);
    threads.emplace_back(job, begin, end);
    begin = end;
  }

  for (auto &t : threads) {
    t.join();
  }
  return results;
}

} // namespace isse::analysis
