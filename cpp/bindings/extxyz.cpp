#include "extxyz.hpp"
#include "parse_extxyz.hpp"

#include <cerrno>
#include <filesystem>
#include <ios>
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

template <typename Read>
auto with_extxyz_io_errors(Read read) {
  try {
    nb::gil_scoped_release release;
    return read();
  } catch (const std::filesystem::filesystem_error &error) {
    const auto filename = error.path1().string();
    errno = error.code().value();
    PyErr_SetFromErrnoWithFilename(PyExc_OSError, filename.c_str());
    throw nb::python_error();
  } catch (const std::ios_base::failure &error) {
    PyErr_SetString(PyExc_OSError, error.what());
    throw nb::python_error();
  }
}

template <typename Container>
nb::object buffer_to_numpy(Container &values, std::size_t n_columns,
                           const nb::object &owner) {

  if (n_columns == 0 || values.size() % n_columns != 0) {
    throw std::invalid_argument("Invalid array dimensions");
  }

  if (values.empty()) {
    return nb::none();
  }

  using Scalar = typename Container::value_type;
  if (n_columns == 1) {
    return nb::ndarray<nb::numpy, Scalar>(values.data(), {values.size()}, owner)
        .cast();
  }

  return nb::ndarray<nb::numpy, Scalar>(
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

  m.def(
      "index_frames",
      [](const std::string &filename) {
        return with_extxyz_io_errors(
            [&] { return extxyz::index_frames(filename); });
      },
      nb::arg("filename"));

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
        return with_extxyz_io_errors([&] {
          return extxyz::read_frame(filename, std::streampos(offset));
        });
      },
      nb::arg("filename"), nb::arg("offset"));
  m.def(
      "read_frames",
      [](const std::string &filename,
         const std::vector<std::streamoff> &offsets, std::size_t n_threads) {
        return with_extxyz_io_errors([&] {
          std::vector<std::streampos> positions(offsets.begin(), offsets.end());
          return extxyz::read_frames(filename, positions, n_threads);
        });
      },
      nb::arg("filename"), nb::arg("offsets"), nb::arg("n_threads") = 1);
}
