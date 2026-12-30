#pragma once

#include <cerrno>
#include <filesystem>
#include <fstream>
#include <ios>
#include <istream>
#include <stdexcept>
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

inline void seek_to_offset(std::istream &file, std::streampos offset) {
  if (file.bad()) {
    throw std::ios_base::failure("Invalid stream state");
  }
  file.clear();
  if (!file.seekg(offset)) {
    throw std::ios_base::failure("Unable to seek to frame offset");
  }
}

inline void require_line(std::istream &file, std::string &line,
                         std::string_view io_error,
                         std::string_view eof_error) {
  if (!std::getline(file, line)) {
    if (file.bad() || !file.eof()) {
      throw std::ios_base::failure(std::string(io_error));
    }
    throw std::invalid_argument(std::string(eof_error));
  }
}

} // namespace isse::io::file_io
