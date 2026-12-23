#include "extxyz.hpp"
#include "parse_extxyz.hpp"

#include <iosfwd>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;
namespace extxyz = isse::io::extxyz;

namespace {

template <typename Container>
nb::object buffer_to_numpy(Container &values, std::size_t n_columns,
                           const nb::object &owner) {

  if (n_columns == 0 || values.size() % n_columns != 0) {
    throw std::invalid_argument("Invalid array dimensions");
  }

  if (values.empty()) {
    return nb::none();
  }

  if (n_columns == 1) {
    return nb::ndarray<nb::numpy, double>(values.data(), {values.size()}, owner)
        .cast();
  }

  return nb::ndarray<nb::numpy, double>(
             values.data(), {values.size() / n_columns, n_columns}, owner)
      .cast();
}

} // namespace

void isse::bindings::bind_extxyz(nb::module_ &m) {

  // Trajectory index
  nb::class_<extxyz::TrajectoryIndex>(m, "TrajectoryIndex")
      .def_ro("has_time", &extxyz::TrajectoryIndex::has_time)
      .def_prop_ro("offsets", [](const extxyz::TrajectoryIndex &idx) {
        std::vector<std::streamoff> offsets;
        offsets.reserve(idx.offsets.size());

        for (const auto &position : idx.offsets) {
          offsets.push_back(static_cast<std::streamoff>(position));
        }

        return offsets;
      });

  m.def("index_frames", &extxyz::index_frames, nb::arg("filename"),
        nb::call_guard<nb::gil_scoped_release>());

  // Frame data
  nb::class_<extxyz::FrameData>(m, "FrameData")
      .def_ro("symbols", &extxyz::FrameData::symbols)

      .def_prop_ro(
          "n_atoms",
          [](const extxyz::FrameData &frame) { return frame.header.n_atoms; })

      .def_prop_ro(
          "timestep",
          [](const extxyz::FrameData &frame) { return frame.header.timestep; })

      .def_prop_ro(
          "pbc", [](const extxyz::FrameData &frame) { return frame.header.pbc; })

      .def_prop_ro("positions",
                   [](extxyz::FrameData &frame) {
                     nb::object owner =
                         nb::cast(&frame, nb::rv_policy::reference);
                     return buffer_to_numpy(frame.positions, 3, owner);
                   })

      .def_prop_ro("velocities",
                   [](extxyz::FrameData &frame) {
                     nb::object owner =
                         nb::cast(&frame, nb::rv_policy::reference);
                     return buffer_to_numpy(frame.velocities, 3, owner);
                   })

      .def_prop_ro("forces",
                   [](extxyz::FrameData &frame) {
                     nb::object owner =
                         nb::cast(&frame, nb::rv_policy::reference);
                     return buffer_to_numpy(frame.forces, 3, owner);
                   })

      .def_prop_ro(
          "unwrapped_positions",
          [](extxyz::FrameData &frame) {
            nb::object owner = nb::cast(&frame, nb::rv_policy::reference);
            return buffer_to_numpy(frame.unwrapped_positions, 3, owner);
          })

      .def_prop_ro("masses",
                   [](extxyz::FrameData &frame) {
                     nb::object owner =
                         nb::cast(&frame, nb::rv_policy::reference);
                     return buffer_to_numpy(frame.masses, 1, owner);
                   })

      .def_prop_ro("groups",
                   [](extxyz::FrameData &frame) {
                     nb::object owner =
                         nb::cast(&frame, nb::rv_policy::reference);
                     return buffer_to_numpy(frame.groups, 1, owner);
                   })

      .def_prop_ro("cell", [](extxyz::FrameData &frame) {
        nb::object owner = nb::cast(&frame, nb::rv_policy::reference);
        return buffer_to_numpy(frame.header.cell, 3, owner);
      });

  // Frame reader
  m.def(
      "read_frame",
      [](const std::string &filename, std::streamoff offset) {
        return extxyz::read_frame(filename, std::streampos(offset));
      },
      nb::arg("filename"), nb::arg("offset"),
      nb::call_guard<nb::gil_scoped_release>());
  m.def(
      "read_frames",
      [](const std::string &filename,
         const std::vector<std::streamoff> &offsets, std::size_t n_threads) {
        std::vector<std::streampos> positions(offsets.begin(), offsets.end());
        return extxyz::read_frames(filename, positions, n_threads);
      },
      nb::arg("filename"), nb::arg("offsets"), nb::arg("n_threads") = 1,
      nb::call_guard<nb::gil_scoped_release>());
}
