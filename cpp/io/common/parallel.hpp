#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>
#include <iosfwd>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "file_io.hpp"

namespace isse::io::parallel {

template <typename Frame, typename FrameReader>
std::vector<Frame> read_frames(const std::string &filename,
                               const std::vector<std::streampos> &offsets,
                               std::size_t n_threads,
                               const FrameReader &read_frame) {
  if (n_threads == 0) {
    throw std::invalid_argument("Number of threads must be positive");
  }

  if (offsets.empty()) {
    throw std::invalid_argument("Offsets vector cannot be empty");
  }

  const std::size_t n_frames = offsets.size();
  n_threads = std::min(n_threads, n_frames);

  std::vector<Frame> frames(n_frames);

  if (n_threads == 1) {
    auto file = file_io::open_input_file(filename);

    for (std::size_t i = 0; i < n_frames; ++i) {
      frames[i] = read_frame(file, offsets[i]);
    }

    return frames;
  }

  std::vector<std::exception_ptr> errors(n_threads);
  std::vector<std::jthread> workers;
  workers.reserve(n_threads);

  const std::size_t quotient = n_frames / n_threads;
  const std::size_t remainder = n_frames % n_threads;

  std::size_t begin = 0;

  for (std::size_t i = 0; i < n_threads; ++i) {
    const std::size_t chunk_size = quotient + (i < remainder ? 1 : 0);
    const std::size_t end = begin + chunk_size;

    auto job = [i, begin, end, &frames, &offsets, &filename, &errors,
                &read_frame]() {
      try {
        auto file = file_io::open_input_file(filename);

        for (std::size_t j = begin; j < end; ++j) {
          frames[j] = read_frame(file, offsets[j]);
        }
      } catch (...) {
        errors[i] = std::current_exception();
      }
    };

    workers.emplace_back(job);
    begin = end;
  }

  for (auto &worker : workers) {
    worker.join();
  }

  for (const auto &error : errors) {
    if (error) {
      std::rethrow_exception(error);
    }
  }

  return frames;
}

} // namespace isse::io::parallel
