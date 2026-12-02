# A project that adds mcfcg, configured by the Consumer.Cache ctest test with an
# empty CMAKE_BUILD_TYPE: mcfcg and the HiGHS it fetches must leave the
# consumer's value alone (gh #72), and still compile with Release's flags.
cmake_minimum_required(VERSION 3.21)
project(mcfcg_consumer LANGUAGES C CXX)

set(_flags "${CMAKE_C_FLAGS}|${CMAKE_CXX_FLAGS}")
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. mcfcg)

if(CMAKE_BUILD_TYPE OR NOT "$CACHE{CMAKE_BUILD_TYPE}" STREQUAL "")
    message(FATAL_ERROR
        "adding mcfcg set the consumer's CMAKE_BUILD_TYPE: "
        "'${CMAKE_BUILD_TYPE}', cache '$CACHE{CMAKE_BUILD_TYPE}'")
endif()
if(NOT "${CMAKE_C_FLAGS}|${CMAKE_CXX_FLAGS}" STREQUAL "${_flags}")
    message(FATAL_ERROR "adding mcfcg changed the consumer's compile flags")
endif()

# Each target's directory: the consumer's configuration, so the paths it links
# by are those the targets are built at, and Release's flags.
foreach(_target mcfcg highs)
    get_target_property(_dir ${_target} SOURCE_DIR)
    get_directory_property(_type DIRECTORY ${_dir} DEFINITION CMAKE_BUILD_TYPE)
    if(NOT "${_type}" STREQUAL "")
        message(FATAL_ERROR "${_target} builds as '${_type}', its consumer as ''")
    endif()
    get_directory_property(_cxx DIRECTORY ${_dir} DEFINITION CMAKE_CXX_FLAGS)
    string(FIND "${_cxx}" "${CMAKE_CXX_FLAGS_RELEASE}" _at)
    if(_at EQUAL -1)
        message(FATAL_ERROR "${_target} compiles with '${_cxx}', without Release's flags")
    endif()
endforeach()
