#pragma once

#include <cstdint>
#include <memory>
#include <type_traits>

#include <nanobind/ndarray.h>

namespace isse::bindings::utils {

namespace nb = nanobind;

using VectorInput = nb::ndarray<nb::numpy, const double, nb::shape<3>,
                                nb::device::cpu, nb::c_contig>;

using CellInput = nb::ndarray<nb::numpy, const double, nb::shape<3, 3>,
                              nb::device::cpu, nb::c_contig>;

using VectorOutput =
    nb::ndarray<nb::numpy, double, nb::shape<3>, nb::device::cpu, nb::c_contig>;

using ArrayOutput =
    nb::ndarray<nb::numpy, double, nb::ndim<1>, nb::device::cpu, nb::c_contig>;

using PositionsInput = nb::ndarray<nb::numpy, const double, nb::shape<-1, 3>,
                                   nb::device::cpu, nb::c_contig>;

using PositionsOutput = nb::ndarray<nb::numpy, const double, nb::shape<-1, 3>,
                                    nb::device::cpu, nb::c_contig>;
using MatrixOutput =
    nb::ndarray<nb::numpy, double, nb::ndim<2>, nb::device::cpu, nb::c_contig>;

using DisplacementsOutput =
    nb::ndarray<nb::numpy, double, nb::ndim<3>, nb::device::cpu, nb::c_contig>;

using PositionsBatchInput =
    nb::ndarray<nb::numpy, const double, nb::shape<-1, -1, 3>, nb::device::cpu,
                nb::c_contig>;

template <typename Array>
Array require_numpy_input(nb::handle value, nb::handle ndarray_type) {
  Array array;
  if (!PyObject_TypeCheck(
          value.ptr(), reinterpret_cast<PyTypeObject *>(ndarray_type.ptr())) ||
      !nb::try_cast(value, array, false)) {
    throw nb::type_error("Expected a C-contiguous NumPy array with the "
                         "required dtype and shape");
  }
  using Element = std::remove_pointer_t<decltype(array.data())>;
  if (reinterpret_cast<std::uintptr_t>(array.data()) % alignof(Element) != 0) {
    throw nb::type_error("Expected an aligned NumPy array");
  }
  return array;
}

template <typename T> nb::capsule make_buffer_owner(std::unique_ptr<T> buffer) {
  using Element = typename std::unique_ptr<T>::element_type;
  nb::capsule owner(buffer.get(), [](void *ptr) noexcept {
    std::default_delete<T>{}(static_cast<Element *>(ptr));
  });
  buffer.release();
  return owner;
}

} // namespace isse::bindings::utils
