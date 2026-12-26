#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "parse_extxyz.hpp"

namespace extxyz = isse::io::extxyz;

// --------------------------------------------------
// Benchmark utilities
// --------------------------------------------------

struct BenchmarkStats {
  double mean;
  double median;
  double stddev;
};

template <typename F> double benchmark(F &&func) {
  const auto start = std::chrono::steady_clock::now();

  func();

  const auto elapsed = std::chrono::steady_clock::now() - start;

  return std::chrono::duration<double, std::milli>(elapsed).count();
}

template <typename F>
std::vector<double> benchmark_repeated(F &&func, std::size_t repetitions = 10,
                                       std::size_t warmup = 3) {

  if (repetitions == 0) {
    throw std::invalid_argument("Repetitions must be positive");
  }

  std::vector<double> results(repetitions);

  for (std::size_t i = 0; i < warmup; ++i) {
    func();
  }

  for (auto &value : results) {
    value = benchmark(func);
  }

  return results;
}

BenchmarkStats compute_stats(const std::vector<double> &times) {
  if (times.empty()) {
    throw std::invalid_argument("No benchmark measurements");
  }

  const std::size_t n = times.size();

  const double mean = std::accumulate(times.begin(), times.end(), 0.0) / n;

  auto sorted = times;
  std::sort(sorted.begin(), sorted.end());

  const double median =
      n % 2 == 0 ? (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0 : sorted[n / 2];

  double variance = 0.0;

  for (const double value : times) {
    const double delta = value - mean;
    variance += delta * delta;
  }

  const double stddev = n > 1 ? std::sqrt(variance / (n - 1)) : 0.0;

  return {mean, median, stddev};
}

void print_stats(const std::string &label, const BenchmarkStats &stats) {

  std::cout << std::left << std::setw(32) << label << std::right
            << std::setw(12) << stats.mean << std::setw(12) << stats.median
            << std::setw(12) << stats.stddev << '\n';
}

void print_scaling_stats(std::size_t n_threads, const BenchmarkStats &stats,
                         double serial_median) {

  const double speedup = serial_median / stats.median;
  const double efficiency = 100.0 * speedup / n_threads;

  std::cout << std::right << std::setw(10) << n_threads << std::setw(12)
            << stats.mean << std::setw(12) << stats.median << std::setw(12)
            << stats.stddev << std::setw(12) << speedup << std::setw(14)
            << efficiency << '\n';
}

// --------------------------------------------------
// Reading strategies
// --------------------------------------------------

std::vector<extxyz::FrameData>
read_frames_individually(const std::string &filename,
                         const std::vector<std::streampos> &offsets) {

  std::vector<extxyz::FrameData> frames(offsets.size());

  for (std::size_t i = 0; i < offsets.size(); ++i) {
    frames[i] = extxyz::read_frame(filename, offsets[i]);
  }

  return frames;
}

// --------------------------------------------------
// Numerical validation
// --------------------------------------------------

bool frames_equal(const extxyz::FrameData &a, const extxyz::FrameData &b) {

  const auto &layout_a = a.header.layout;
  const auto &layout_b = b.header.layout;

  if (layout_a.n_columns != layout_b.n_columns ||
      layout_a.properties.size() != layout_b.properties.size()) {
    return false;
  }

  for (const auto &[name, property] : layout_a.properties) {
    const auto it = layout_b.properties.find(name);

    if (it == layout_b.properties.end()) {
      return false;
    }

    const auto &other = it->second;

    if (property.type != other.type || property.n_cols != other.n_cols ||
        property.column != other.column) {
      return false;
    }
  }

  return a.header.n_atoms == b.header.n_atoms &&
         a.header.cell == b.header.cell &&
         a.header.timestep == b.header.timestep && a.symbols == b.symbols &&
         a.positions == b.positions && a.velocities == b.velocities &&
         a.forces == b.forces &&
         a.unwrapped_positions == b.unwrapped_positions &&
         a.masses == b.masses && a.groups == b.groups;
}

void validate(const std::string &filename,
              const std::vector<std::streampos> &offsets,
              std::size_t max_threads) {

  const auto individual = read_frames_individually(filename, offsets);

  for (std::size_t n_threads = 1; n_threads <= max_threads; ++n_threads) {

    const auto batch = extxyz::read_frames(filename, offsets, n_threads);

    if (individual.size() != batch.size()) {
      throw std::runtime_error("Frame count mismatch");
    }

    for (std::size_t i = 0; i < individual.size(); ++i) {
      if (!frames_equal(individual[i], batch[i])) {
        throw std::runtime_error("Frame mismatch at index " +
                                 std::to_string(i) + " using " +
                                 std::to_string(n_threads) + " threads");
      }
    }

    std::cout << "Validation passed: " << individual.size() << "/"
              << offsets.size() << " frames using " << n_threads
              << " thread(s)\n";
  }
}

// --------------------------------------------------
// Main benchmark
// --------------------------------------------------

int main(int argc, char **argv) {
  const std::string filename = argc > 1 ? argv[1] : "traj2ps.xyz";

  constexpr std::size_t repetitions = 10;
  constexpr std::size_t warmup = 3;
  constexpr std::size_t max_threads = 16;

  const auto traj_idx = extxyz::index_frames(filename);
  const auto &offsets = traj_idx.offsets;

  const std::size_t thread_limit = std::min(max_threads, offsets.size());

  std::cout << "ExtXYZ parser benchmark\n";
  std::cout << "File: " << filename << '\n';
  std::cout << "Frames: " << offsets.size() << '\n';
  std::cout << "Repetitions: " << repetitions << '\n';
  std::cout << "Warmup: " << warmup << '\n';
  std::cout << "Maximum threads: " << thread_limit << "\n\n";

  // ------------------------------------------------
  // Numerical validation
  // ------------------------------------------------

  validate(filename, offsets, thread_limit);

  // ------------------------------------------------
  // Serial benchmarks
  // ------------------------------------------------

  const auto index_times =
      benchmark_repeated([&]() { auto index = extxyz::index_frames(filename); },
                         repetitions, warmup);

  const auto single_times = benchmark_repeated(
      [&]() { auto frame = extxyz::read_frame(filename, offsets.front()); },
      repetitions, warmup);

  const auto individual_times = benchmark_repeated(
      [&]() { auto frames = read_frames_individually(filename, offsets); },
      repetitions, warmup);

  const auto batch_times = benchmark_repeated(
      [&]() { auto frames = extxyz::read_frames(filename, offsets, 1); },
      repetitions, warmup);

  const auto index_stats = compute_stats(index_times);
  const auto single_stats = compute_stats(single_times);
  const auto individual_stats = compute_stats(individual_times);
  const auto batch_stats = compute_stats(batch_times);

  // ------------------------------------------------
  // Serial benchmark results
  // ------------------------------------------------

  std::cout << std::fixed << std::setprecision(3);

  std::cout << "\nSerial benchmark\n";
  std::cout << "All times in milliseconds\n\n";

  std::cout << std::left << std::setw(32) << "Operation" << std::right
            << std::setw(12) << "Mean" << std::setw(12) << "Median"
            << std::setw(12) << "Stddev" << '\n';

  std::cout << std::string(68, '-') << '\n';

  print_stats("Indexing", index_stats);
  print_stats("Single frame", single_stats);
  print_stats("All frames (individual)", individual_stats);
  print_stats("All frames (batch)", batch_stats);

  const double batch_speedup = individual_stats.median / batch_stats.median;

  const double time_reduction =
      100.0 * (1.0 - batch_stats.median / individual_stats.median);

  std::cout << "\nBatch reading speedup: " << batch_speedup << "x\n";

  std::cout << "Time reduction: " << time_reduction << "%\n";

  std::cout << "Median time saved: "
            << individual_stats.median - batch_stats.median << " ms\n";

  // ------------------------------------------------
  // Parallel scaling benchmark
  // ------------------------------------------------

  std::cout << "\nParallel scaling benchmark\n";
  std::cout << "All times in milliseconds\n\n";

  std::cout << std::right << std::setw(10) << "Threads" << std::setw(12)
            << "Mean" << std::setw(12) << "Median" << std::setw(12) << "Stddev"
            << std::setw(12) << "Speedup" << std::setw(14) << "Efficiency (%)"
            << '\n';

  std::cout << std::string(72, '-') << '\n';

  const double serial_median = batch_stats.median;

  std::size_t best_threads = 1;
  double best_median = serial_median;

  print_scaling_stats(1, batch_stats, serial_median);

  for (std::size_t n_threads = 2; n_threads <= thread_limit; ++n_threads) {

    const auto times = benchmark_repeated(
        [&]() {
          auto frames = extxyz::read_frames(filename, offsets, n_threads);
        },
        repetitions, warmup);

    const auto stats = compute_stats(times);

    print_scaling_stats(n_threads, stats, serial_median);

    if (stats.median < best_median) {
      best_median = stats.median;
      best_threads = n_threads;
    }
  }

  // ------------------------------------------------
  // Parallel benchmark summary
  // ------------------------------------------------

  const double best_speedup = serial_median / best_median;

  const double best_efficiency = 100.0 * best_speedup / best_threads;

  const double parallel_time_reduction =
      100.0 * (1.0 - best_median / serial_median);

  const double serial_total = index_stats.median + serial_median;

  const double parallel_total = index_stats.median + best_median;

  const double total_speedup = serial_total / parallel_total;

  std::cout << "\nParallel benchmark summary\n";
  std::cout << std::string(40, '-') << '\n';

  std::cout << "Best thread count: " << best_threads << '\n';
  std::cout << "Serial median: " << serial_median << " ms\n";
  std::cout << "Parallel median: " << best_median << " ms\n";
  std::cout << "Parallel speedup: " << best_speedup << "x\n";
  std::cout << "Parallel efficiency: " << best_efficiency << "%\n";
  std::cout << "Time reduction: " << parallel_time_reduction << "%\n";

  std::cout << "\nEstimated total (indexing + reading)\n";
  std::cout << std::string(40, '-') << '\n';

  std::cout << "Serial total: " << serial_total << " ms\n";
  std::cout << "Parallel total: " << parallel_total << " ms\n";
  std::cout << "Total speedup: " << total_speedup << "x\n";

  return 0;
}
