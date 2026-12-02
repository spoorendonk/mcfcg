# A project that adds mcfcg, configured by the Consumer.Cache ctest test with an
# empty CMAKE_BUILD_TYPE: mcfcg and the HiGHS it fetches must leave the
# consumer's value alone (gh #72), and still build Release themselves.
cmake_minimum_required(VERSION 3.21)
project(mcfcg_consumer LANGUAGES C CXX)

add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. mcfcg)

if(CMAKE_BUILD_TYPE OR NOT "$CACHE{CMAKE_BUILD_TYPE}" STREQUAL "")
    message(FATAL_ERROR
        "adding mcfcg set the consumer's CMAKE_BUILD_TYPE: "
        "'${CMAKE_BUILD_TYPE}', cache '$CACHE{CMAKE_BUILD_TYPE}'")
endif()

# The build type each target's directory compiles with.
foreach(_target mcfcg highs)
    get_target_property(_dir ${_target} SOURCE_DIR)
    get_directory_property(_type DIRECTORY ${_dir} DEFINITION CMAKE_BUILD_TYPE)
    if(NOT _type STREQUAL "Release")
        message(FATAL_ERROR "${_target} builds as '${_type}', not Release")
    endif()
endforeach()
