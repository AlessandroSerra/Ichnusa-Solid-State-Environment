#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <ios>
#include <istream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../common/file_io.hpp"
#include "../common/parsing.hpp"
#include "parse_extxyz.hpp"

namespace isse::io::extxyz {

namespace parsing = isse::io::parsing;
namespace file_io = isse::io::file_io;

namespace {

std::int64_t parse_atom_count(std::string_view line) {
  return parsing::parse_positive_int(parsing::trim_left(line));
}

PropertiesLayout parse_properties(const std::string &properties) {
  std::vector<std::string> splits = parsing::split(properties, ':');
  PropertiesLayout layout;

  if (splits.size() % 3 != 0) {
    throw std::invalid_argument("Bad formatting in properties field");
  }

  for (std::size_t i = 0; i < splits.size(); i += 3) {
    if (splits[i + 1].size() != 1) {
      throw std::invalid_argument("Bad formatting in properties field");
    }

    if (splits[i].empty() || layout.properties.count(splits[i]) != 0) {
      throw std::invalid_argument("Empty or duplicate property name");
    }

    char type = splits[i + 1][0];

    const auto width = parsing::parse_positive_int(splits[i + 2]);
    if (!std::in_range<std::size_t>(width)) {
      throw std::overflow_error("ExtXYZ property column count is too large");
    }
    const auto n_cols = static_cast<std::size_t>(width);
    if (n_cols > std::numeric_limits<std::size_t>::max() - layout.n_columns) {
      throw std::overflow_error("ExtXYZ property column count is too large");
    }

    Property property_map = {type, n_cols, layout.n_columns};

    layout.properties[splits[i]] = property_map;
    layout.n_columns += n_cols;
  }

  return layout;
}

std::vector<std::string> tokenize_header(const std::string &header) {
  std::vector<std::string> tokens;
  std::string token;
  char closing = '\0';
  bool escaped = false;
  bool closed_legacy_array = false;

  for (char s : header) {
    if (closing != '\0') {
      if (escaped) {
        token += s == 'n' ? '\n' : s;
        escaped = false;
      } else if (closing == '"' && s == '\\') {
        escaped = true;
      } else if (s == closing) {
        closed_legacy_array = closing != '"';
        closing = '\0';
      } else {
        token += s;
      }
    } else if (std::isspace(static_cast<unsigned char>(s))) {
      if (!token.empty()) {
        tokens.push_back(token);
        token.clear();
      }
      closed_legacy_array = false;
    } else if (closed_legacy_array) {
      throw std::invalid_argument(
          "Expected whitespace after legacy array in ExtXYZ header");
    } else if (s == '"') {
      closing = '"';
    } else if ((s == '\'' || s == '{') && token.size() > 1 &&
               token.find('=') == token.size() - 1) {
      closing = s == '{' ? '}' : '\'';
    } else {
      token += s;
    }
  }

  if (closing == '"') {
    throw std::invalid_argument("Unclosed quotation mark in ExtXYZ header");
  }
  if (closing != '\0') {
    throw std::invalid_argument("Unclosed legacy array in ExtXYZ header");
  }
  if (!token.empty()) {
    tokens.push_back(token);
  }

  return tokens;
}

std::array<bool, 3> parse_pbc(std::string_view pbc) {
  std::array<bool, 3> pbc_values;

  for (auto &v : pbc_values) {
    v = parsing::string_to_bool(parsing::next_token(pbc));
  }
  if (!parsing::next_token(pbc).empty()) {
    throw std::invalid_argument("Unexpected values in PBC field");
  }
  return pbc_values;
}

std::array<double, 9> parse_lattice(std::string_view lattice) {
  std::array<double, 9> cell;

  for (auto &v : cell) {
    v = parsing::string_to_double(parsing::next_token(lattice));
  }

  if (!parsing::next_token(lattice).empty()) {
    throw std::invalid_argument("Unexpected values in Lattice field");
  }

  return cell;
}

std::unordered_map<std::string, std::string>
parse_header(const std::string &header) {
  std::unordered_map<std::string, std::string> fields;
  std::vector<std::string> tokens = tokenize_header(header);

  for (const auto &v : tokens) {
    std::size_t pos = v.find('=');

    if (pos == std::string::npos || pos == 0) {
      throw std::invalid_argument("ExtXYZ header without equal sign");
    }

    std::string key = v.substr(0, pos);
    std::string value = v.substr(pos + 1);

    fields[key] = value;
  }

  return fields;
}

FrameHeader parse_frame_header(std::int64_t n_atoms,
                               const std::string &header) {
  if (n_atoms <= 0) {
    throw std::invalid_argument("Number of atoms cannot be zero or negative");
  }

  std::unordered_map<std::string, std::string> fields = parse_header(header);

  if (fields.count("Lattice") == 0 || fields.count("Properties") == 0) {
    throw std::invalid_argument(
        "Cannot parse ExtXYZ file without Properties or Lattice field");
  }

  FrameHeader frame;
  frame.n_atoms = n_atoms;
  frame.cell = parse_lattice(fields.at("Lattice"));
  frame.layout = parse_properties(fields.at("Properties"));

  if (frame.layout.properties.count("pos") == 0) {
    throw std::invalid_argument("Missing pos field inside properties");
  }

  const Property &pos = frame.layout.properties.at("pos");

  if (pos.type != 'R' || pos.n_cols != 3) {
    throw std::invalid_argument(
        "Bad formatting of pos field inside properties");
  }

  if (frame.layout.properties.count("species") == 0) {
    throw std::invalid_argument("Missing species field inside properties");
  }

  const Property &species = frame.layout.properties.at("species");

  if (species.type != 'S' || species.n_cols != 1) {
    throw std::invalid_argument(
        "Bad formatting of species field inside properties");
  }

  if (fields.count("Time") != 0) {
    frame.timestep = parsing::string_to_double(fields.at("Time"));
  }
  if (fields.count("pbc") != 0) {
    frame.pbc = parse_pbc(fields.at("pbc"));
  }

  return frame;
}

FrameData read_frame(std::istream &file, std::streampos offset) {

  if (file.bad()) {
    throw std::ios_base::failure("Invalid stream state");
  }
  file.clear();

  if (!file.seekg(offset)) {
    throw std::ios_base::failure("Unable to seek to frame offset");
  }

  std::string line;

  if (!std::getline(file, line)) {
    if (file.bad() || !file.eof()) {
      throw std::ios_base::failure("Unable to read ExtXYZ file");
    }

    throw std::invalid_argument("Unable to read atom count");
  }

  const std::int64_t n_atoms = parse_atom_count(line);

  if (!std::getline(file, line)) {
    if (file.bad() || !file.eof()) {
      throw std::ios_base::failure("Unable to read ExtXYZ file");
    }

    throw std::invalid_argument("Unable to read frame header");
  }

  FrameData frame;
  frame.header = parse_frame_header(n_atoms, line);

  if (!std::in_range<std::size_t>(n_atoms)) {
    throw std::overflow_error("ExtXYZ atom count is too large");
  }
  const auto n = static_cast<std::size_t>(n_atoms);
  if (n > frame.symbols.max_size() || n > frame.positions.max_size() / 3) {
    throw std::overflow_error("ExtXYZ atom count is too large");
  }
  const std::size_t n_columns = frame.header.layout.n_columns;
  if (n_columns > std::vector<std::string_view>().max_size()) {
    throw std::overflow_error("ExtXYZ property column count is too large");
  }

  frame.symbols.resize(n);
  frame.positions.resize(3 * n);

  const auto &properties = frame.header.layout.properties;
  const std::size_t species_col = properties.at("species").column;
  const std::size_t pos_col = properties.at("pos").column;

  const bool has_velocities = properties.count("vel") != 0;
  std::size_t vel_col = 0;

  if (has_velocities) {
    const Property &vel = properties.at("vel");

    if (vel.type != 'R' || vel.n_cols != 3) {
      throw std::invalid_argument("Invalid velocity property");
    }

    vel_col = vel.column;
    frame.velocities.resize(3 * n);
  }

  const bool has_forces = properties.count("force") != 0;
  std::size_t force_col = 0;

  if (has_forces) {
    const Property &force = properties.at("force");

    if (force.type != 'R' || force.n_cols != 3) {
      throw std::invalid_argument("Invalid force property");
    }

    force_col = force.column;
    frame.forces.resize(3 * n);
  }

  const bool has_unwrapped_positions =
      properties.count("unwrapped_position") != 0;

  std::size_t unwrapped_pos_col = 0;

  if (has_unwrapped_positions) {
    const Property &unwrapped_pos = properties.at("unwrapped_position");

    if (unwrapped_pos.type != 'R' || unwrapped_pos.n_cols != 3) {
      throw std::invalid_argument("Invalid unwrapped position property");
    }

    unwrapped_pos_col = unwrapped_pos.column;
    frame.unwrapped_positions.resize(3 * n);
  }

  const bool has_masses = properties.count("mass") != 0;
  std::size_t mass_col = 0;

  if (has_masses) {
    const Property &mass = properties.at("mass");

    if (mass.type != 'R' || mass.n_cols != 1) {
      throw std::invalid_argument("Invalid mass property");
    }

    mass_col = mass.column;
    frame.masses.resize(n);
  }

  const bool has_groups = properties.count("group") != 0;
  std::size_t group_col = 0;

  if (has_groups) {
    const Property &group = properties.at("group");

    if (group.type != 'I' || group.n_cols != 1) {
      throw std::invalid_argument("Invalid group property");
    }

    group_col = group.column;
    frame.groups.resize(n);
  }

  std::vector<std::string_view> values(n_columns);

  for (std::size_t i = 0; i < n; ++i) {
    if (!std::getline(file, line)) {
      if (file.bad() || !file.eof()) {
        throw std::ios_base::failure("Unable to read ExtXYZ file");
      }

      throw std::invalid_argument("Incomplete ExtXYZ frame");
    }

    std::string_view remaining(line);

    for (auto &value : values) {
      value = parsing::next_token(remaining);

      if (value.empty()) {
        throw std::invalid_argument("Unexpected number of columns");
      }
    }

    if (!parsing::next_token(remaining).empty()) {
      throw std::invalid_argument("Unexpected number of columns");
    }

    const std::size_t base = 3 * i;

    frame.symbols[i] = values[species_col];

    for (std::size_t j = 0; j < 3; ++j) {
      frame.positions[base + j] =
          parsing::string_to_double(values[pos_col + j]);
    }

    if (has_velocities) {
      for (std::size_t j = 0; j < 3; ++j) {
        frame.velocities[base + j] =
            parsing::string_to_double(values[vel_col + j]);
      }
    }

    if (has_forces) {
      for (std::size_t j = 0; j < 3; ++j) {
        frame.forces[base + j] =
            parsing::string_to_double(values[force_col + j]);
      }
    }

    if (has_unwrapped_positions) {
      for (std::size_t j = 0; j < 3; ++j) {
        frame.unwrapped_positions[base + j] =
            parsing::string_to_double(values[unwrapped_pos_col + j]);
      }
    }

    if (has_masses) {
      frame.masses[i] = parsing::string_to_double(values[mass_col]);
    }

    if (has_groups) {
      frame.groups[i] = parsing::parse_non_negative_int(values[group_col]);
    }
  }

  return frame;
}

} // namespace

TrajectoryIndex index_frames(const std::string &filename) {
  auto file = file_io::open_input_file(filename);

  TrajectoryIndex traj_idx;
  std::string line;
  std::streampos offset = file.tellg();
  bool saw_blank_line = false;

  while (std::getline(file, line)) {
    if (parsing::is_blank(line)) {
      saw_blank_line = true;
      continue;
    }
    if (saw_blank_line) {
      throw std::invalid_argument(
          "Blank lines are only allowed at the end of an ExtXYZ file");
    }

    const std::int64_t n_atoms = parse_atom_count(line);

    if (std::getline(file, line)) {
      const auto fields = parse_header(line);
      traj_idx.has_time = traj_idx.has_time && fields.contains("Time");

      if (!fields.contains("Lattice") || !fields.contains("Properties")) {
        throw std::invalid_argument(
            "Cannot parse ExtXYZ file without Properties or Lattice field");
      }
    } else {
      if (file.bad() || !file.eof()) {
        throw std::ios_base::failure("Unable to read ExtXYZ file");
      }

      throw std::invalid_argument("Unable to read line inside file");
    }

    for (std::int64_t i = 0; i < n_atoms; ++i) {
      if (!std::getline(file, line)) {
        if (file.bad() || !file.eof()) {
          throw std::ios_base::failure("Unable to read ExtXYZ file");
        }

        throw std::invalid_argument("Incomplete ExtXYZ frame");
      }
    }

    traj_idx.offsets.push_back(offset);
    offset = file.tellg();
  }

  if (file.bad() || !file.eof()) {
    throw std::ios_base::failure("Unable to fully parse file");
  }

  if (traj_idx.offsets.empty()) {
    throw std::invalid_argument("No frames inside file");
  }

  return traj_idx;
}

FrameData read_frame(const std::string &filename, std::streampos offset) {
  auto file = file_io::open_input_file(filename);
  return read_frame(file, offset);
}

std::vector<FrameData> read_frames(const std::string &filename,
                                   const std::vector<std::streampos> &offsets,
                                   std::size_t n_threads) {

  if (n_threads == 0) {
    throw std::invalid_argument("Number of threads must be positive");
  }

  if (offsets.empty()) {
    throw std::invalid_argument("Offsets vector cannot be empty");
  }

  const std::size_t n_frames = offsets.size();

  n_threads = std::min(n_threads, n_frames);

  std::vector<FrameData> frames(n_frames);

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

    auto job = [i, begin, end, &frames, &offsets, &filename, &errors]() {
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

} // namespace isse::io::extxyz
