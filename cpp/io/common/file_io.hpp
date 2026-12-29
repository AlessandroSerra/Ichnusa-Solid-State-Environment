#pragma once

#include <cerrno>
#include <filesystem>
#include <fstream>
#include <string>
#include <system_error>

namespace isse::io::file_io {

inline std::ifstream open_input_file(const std::string &filename) {
  errno = 0;
  std::ifstream file(filename, std::ios::binary);
  const int error = errno;
  if (!file.is_open()) {
    throw std::filesystem::filesystem_error(
        "Unable to open file", filename,
        std::error_code(error != 0 ? error : EIO, std::generic_category()));
  }
  return file;
}

} // namespace isse::io::file_io
