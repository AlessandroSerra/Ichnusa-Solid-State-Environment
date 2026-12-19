add_library(mic_kernel STATIC mic_kernel.cpp)
target_compile_features(mic_kernel PUBLIC cxx_std_20)

set_target_properties(mic_kernel PROPERTIES
    POSITION_INDEPENDENT_CODE ON
)

if(MSVC)
  target_compile_options(mic_kernel PRIVATE /W4)
else()
  target_compile_options(mic_kernel PRIVATE -Wall -Wextra)
endif()
