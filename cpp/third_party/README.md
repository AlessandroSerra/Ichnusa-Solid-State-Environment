# Third-party dependencies

## fast_float

- Version: v8.3.2
- Repository: <https://github.com/fastfloat/fast_float>
- Integration: vendored, header-only CMake dependency
- License: see upstream license files in `fast_float/`
- Purpose: efficient floating-point parsing

The upstream source code is vendored to ensure reproducible
builds without requiring network access during CMake configuration.

## eigen

- Version: v5.0.1
- Repository: <https://gitlab.com/libeigen/eigen>
- Integration: vendored, header-only CMake dependency
- License: see upstream license files in `eigen/`
- Purpose: general purpose linear algebra

The upstream source code is vendored to ensure reproducible
builds without requiring network access during CMake configuration.
