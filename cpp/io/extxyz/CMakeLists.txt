add_library(extxyz_parser STATIC parse_extxyz.cpp)
target_compile_features(extxyz_parser PUBLIC cxx_std_20)
find_package(Threads REQUIRED)
target_link_libraries(extxyz_parser PRIVATE FastFloat::fast_float Threads::Threads)

target_include_directories(extxyz_parser PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
)

set_target_properties(extxyz_parser PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

if(MSVC)
  target_compile_options(extxyz_parser PRIVATE /W4)
else()
  target_compile_options(extxyz_parser PRIVATE -Wall -Wextra)
endif()
