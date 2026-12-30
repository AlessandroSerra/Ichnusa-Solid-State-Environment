#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace isse::io::lammpstrj {

struct TrajectoryIndex {
  std::vector<std::streampos> offsets;
};

struct Property {
  char type = '\0';
  std::size_t n_cols = 0;
  std::size_t column = 0;
};

struct PropertiesLayout {
  std::unordered_map<std::string, Property> properties;
  std::size_t n_columns = 0;
};

struct FrameHeader {
  std::int64_t n_atoms = 0;
  std::int64_t timestep = 0;
  std::array<double, 9> cell = {};
  PropertiesLayout layout;
  std::optional<std::array<bool, 3>> pbc;
};

struct FrameData {
  FrameHeader header;
  std::vector<std::string> symbols;
  std::vector<double> positions;
  std::vector<double> velocities;
  std::vector<double> forces;
  std::vector<double> scaled_positions;
  std::vector<double> unwrapped_positions;
  std::vector<double> masses;
  std::vector<std::int64_t> groups;
};

TrajectoryIndex index_frames(const std::string &filename);
FrameData read_frame(const std::string &filename, std::streampos offset);
std::vector<FrameData> read_frames(const std::string &filename,
                                   const std::vector<std::streampos> &offsets,
                                   std::size_t n_threads = 1);

} // namespace isse::io::lammpstrj
