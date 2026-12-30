#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <ios>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

#include "../common/file_io.hpp"
#include "../common/parsing.hpp"
#include "parse_lammpstrj.hpp"

namespace isse::io::lammpstrj {

namespace file_io = isse::io::file_io;

namespace {

constexpr std::string_view io_error = "Unable to read LAMMPS dump file";

enum class BoxKind {
  Orthogonal,
  RestrictedTriclinic,
  GeneralTriclinic,
};

struct BoxHeader {
  BoxKind kind = BoxKind::Orthogonal;
  std::optional<std::array<bool, 3>> pbc;
};

struct BoxInfo {
  std::array<double, 9> cell = {};
  std::array<double, 3> origin = {};
  std::optional<std::array<bool, 3>> pbc;
};

std::int64_t parse_timestep(std::string_view line) {
  return parsing::parse_non_negative_int(parsing::trim_left(line));
}

std::int64_t parse_atom_count(std::string_view line) {
  return parsing::parse_positive_int(parsing::trim_left(line));
}

bool is_non_periodic_boundary(char c) noexcept {
  return c == 'f' || c == 's' || c == 'm';
}

bool has_header_prefix(std::string_view trimmed_line,
                       std::string_view prefix) noexcept {
  return trimmed_line.starts_with(prefix) &&
         trimmed_line.size() > prefix.size() &&
         std::isspace(static_cast<unsigned char>(trimmed_line[prefix.size()]));
}

bool parse_pbc_token(std::string_view tok) {
  if (tok == "pp") {
    return true;
  }
  if (tok.size() == 2 && is_non_periodic_boundary(tok[0]) &&
      is_non_periodic_boundary(tok[1])) {
    return false;
  }
  throw std::invalid_argument("Invalid boundary flag in BOX BOUNDS header");
}

BoxHeader parse_box_header(std::string_view line) {
  if (parsing::next_token(line) != "ITEM:" ||
      parsing::next_token(line) != "BOX" ||
      parsing::next_token(line) != "BOUNDS") {
    throw std::invalid_argument("Expected 'ITEM: BOX BOUNDS' header");
  }

  BoxHeader header;
  std::string_view tok = parsing::next_token(line);
  if (tok.empty()) {
    return header; // Ortogonale senza flag PBC
  }

  if (tok == "xy") {
    if (parsing::next_token(line) != "xz" ||
        parsing::next_token(line) != "yz") {
      throw std::invalid_argument(
          "Invalid tilt keywords in BOX BOUNDS header (expected 'xy xz yz')");
    }
    header.kind = BoxKind::RestrictedTriclinic;
    tok = parsing::next_token(line);
  } else if (tok == "abc") {
    if (parsing::next_token(line) != "origin") {
      throw std::invalid_argument(
          "Invalid keywords in BOX BOUNDS header (expected 'abc origin')");
    }
    header.kind = BoxKind::GeneralTriclinic;
    tok = parsing::next_token(line);
  }
  if (!tok.empty()) {
    std::array<bool, 3> pbc{};
    for (std::size_t i = 0; i < 3; ++i) {
      if (tok.empty()) {
        throw std::invalid_argument(
            "Expected 3 boundary flags in BOX BOUNDS header");
      }
      pbc[i] = parse_pbc_token(tok);
      tok = parsing::next_token(line);
    }
    if (!tok.empty()) {
      throw std::invalid_argument(
          "Unexpected trailing tokens in BOX BOUNDS header");
    }
    header.pbc = pbc;
  }

  return header;
}

template <std::size_t N>
std::array<double, N> parse_box_row(std::string_view line) {
  std::array<double, N> line_values;
  for (auto &v : line_values) {
    v = parsing::string_to_double(parsing::next_token(line));
  }
  if (!parsing::next_token(line).empty()) {
    throw std::invalid_argument("Unexpected trailing tokens in BOX BOUNDS row");
  }
  return line_values;
}

BoxInfo parse_box_block(const std::array<std::string_view, 4> &box_block) {
  const BoxHeader header = parse_box_header(box_block[0]);

  BoxInfo info;
  info.pbc = header.pbc;

  switch (header.kind) {
  case BoxKind::Orthogonal: {
    const auto [xlo, xhi] = parse_box_row<2>(box_block[1]);
    const auto [ylo, yhi] = parse_box_row<2>(box_block[2]);
    const auto [zlo, zhi] = parse_box_row<2>(box_block[3]);

    const double lx = xhi - xlo;
    const double ly = yhi - ylo;
    const double lz = zhi - zlo;

    if (!std::isfinite(lx) || !std::isfinite(ly) || !std::isfinite(lz) ||
        lx <= 0.0 || ly <= 0.0 || lz <= 0.0) {
      throw std::invalid_argument("Invalid orthogonal BOX BOUNDS: box lengths "
                                  "must be finite and positive");
    }

    info.origin = {xlo, ylo, zlo};
    info.cell[0] = lx;
    info.cell[4] = ly;
    info.cell[8] = lz;
    break;
  }
  case BoxKind::RestrictedTriclinic: {
    const auto [xlo_bound, xhi_bound, xy] = parse_box_row<3>(box_block[1]);
    const auto [ylo_bound, yhi_bound, xz] = parse_box_row<3>(box_block[2]);
    const auto [zlo_bound, zhi_bound, yz] = parse_box_row<3>(box_block[3]);

    const double xlo = xlo_bound - std::min({0.0, xy, xz, xy + xz});
    const double xhi = xhi_bound - std::max({0.0, xy, xz, xy + xz});
    const double ylo = ylo_bound - std::min(0.0, yz);
    const double yhi = yhi_bound - std::max(0.0, yz);
    const double zlo = zlo_bound;
    const double zhi = zhi_bound;

    const double lx = xhi - xlo;
    const double ly = yhi - ylo;
    const double lz = zhi - zlo;

    if (!std::isfinite(lx) || !std::isfinite(ly) || !std::isfinite(lz) ||
        lx <= 0.0 || ly <= 0.0 || lz <= 0.0) {
      throw std::invalid_argument("Invalid restricted triclinic BOX BOUNDS: "
                                  "box lengths must be finite and positive");
    }

    info.origin = {xlo, ylo, zlo};
    info.cell = {lx, 0.0, 0.0, xy, ly, 0.0, xz, yz, lz};
    break;
  }
  case BoxKind::GeneralTriclinic: {
    const auto [ax, ay, az, ox] = parse_box_row<4>(box_block[1]);
    const auto [bx, by, bz, oy] = parse_box_row<4>(box_block[2]);
    const auto [cx, cy, cz, oz] = parse_box_row<4>(box_block[3]);

    const double det = cx * (ay * bz - az * by) + cy * (az * bx - ax * bz) +
                       cz * (ax * by - ay * bx);

    if (!std::isfinite(det) || det <= 0.0) {
      throw std::invalid_argument(
          "Invalid general triclinic BOX BOUNDS: edge vectors must form a "
          "finite right-handed basis");
    }

    info.origin = {ox, oy, oz};
    info.cell = {ax, ay, az, bx, by, bz, cx, cy, cz};
    break;
  }
  }
  return info;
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
          "Blank lines are only allowed at the end of a LAMMPS dump file");
    }

    if (parsing::trim(line) != "ITEM: TIMESTEP") {
      throw std::invalid_argument("Expected 'ITEM: TIMESTEP' header");
    }
    file_io::require_line(file, line, io_error,
                          "Incomplete LAMMPS frame: missing timestep");
    static_cast<void>(parse_timestep(line));

    file_io::require_line(
        file, line, io_error,
        "Incomplete LAMMPS frame: missing NUMBER OF ATOMS header");
    if (parsing::trim(line) != "ITEM: NUMBER OF ATOMS") {
      throw std::invalid_argument("Expected 'ITEM: NUMBER OF ATOMS' header");
    }
    file_io::require_line(file, line, io_error,
                          "Incomplete LAMMPS frame: missing atom count");
    const std::int64_t n_atoms = parse_atom_count(line);

    file_io::require_line(file, line, io_error,
                          "Incomplete LAMMPS frame: missing BOX BOUNDS header");

    static_cast<void>(parse_box_header(line));

    for (int i = 0; i < 3; ++i) {
      file_io::require_line(file, line, io_error,
                            "Incomplete LAMMPS frame: missing box bounds");
    }

    file_io::require_line(file, line, io_error,
                          "Incomplete LAMMPS frame: missing ATOMS header");
    if (!has_header_prefix(parsing::trim(line), "ITEM: ATOMS")) {
      throw std::invalid_argument("Expected 'ITEM: ATOMS' header");
    }

    for (std::int64_t i = 0; i < n_atoms; ++i) {
      file_io::require_line(file, line, io_error, "Incomplete LAMMPS frame");
    }

    traj_idx.offsets.push_back(offset);
    offset = file.tellg();
  }

  if (file.bad() || !file.eof()) {
    throw std::ios_base::failure(std::string(io_error));
  }

  if (traj_idx.offsets.empty()) {
    throw std::invalid_argument("No frames inside file");
  }

  return traj_idx;
}

} // namespace isse::io::lammpstrj
