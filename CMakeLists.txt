cmake_minimum_required(VERSION 3.21)  # find_program NO_CACHE (cmake/Lint.cmake)
# VERSION is mcfcg's one version: `mcfcg_cli --version` prints it, and
# test/python/version_test.py holds CITATION.cff, .zenodo.json, the README's
# BibTeX and the FetchContent tags in docs/cpp.md and dev/README.md to it. Bump
# them together at a release, and drop or rewrite the notes beside those
# snippets on what the old tag lacks: they are about that tag only.
project(mcfcg VERSION 0.1.1 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(MCFCG_USE_CUOPT "Enable cuOpt LP solver backend" OFF)
option(MCFCG_CUOPT_DELTA_API
       "Use cuOpt's incremental delta C API (needs the spoorendonk/cuopt fork's cuopt_c_delta.h). ON by default; set OFF only for stock non-fork cuOpt, which falls back to the rebuild-from-scratch path — a serious performance degradation."
       ON)
option(MCFCG_USE_COPT "Enable COPT LP solver backend" OFF)
option(MCFCG_USE_MOSEK "Enable MOSEK LP solver backend" OFF)
option(MCFCG_NATIVE_ARCH "Build with -march=native (host CPU tuning, non-portable binary)" ON)
option(MCFCG_INSTALL_GIT_HOOKS "Point this checkout's core.hooksPath at the tracked .githooks/" ON)

# The git hooks live in .githooks/ under version control, so a fresh clone gets
# them for free -- but git only runs hooks from core.hooksPath, which is
# per-checkout config and cannot be tracked. Configure sets it, since
# `cmake -B build` is the first thing anyone runs here. Idempotent, and it never
# overwrites a value someone else set deliberately: only an unset hooksPath, or
# one already pointing at .githooks, is touched.
# EXISTS, not IS_DIRECTORY: in a linked worktree .git is a file. Top level
# only: FetchContent's clone has a .git too, and a consumer's configure has no
# business setting that clone's hooks.
if(MCFCG_INSTALL_GIT_HOOKS AND PROJECT_IS_TOP_LEVEL AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git")
    find_package(Git QUIET)
    if(GIT_FOUND)
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" config --get core.hooksPath
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            OUTPUT_VARIABLE MCFCG_HOOKS_PATH
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        if(NOT MCFCG_HOOKS_PATH)
            execute_process(
                COMMAND "${GIT_EXECUTABLE}" config core.hooksPath .githooks
                WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
            message(STATUS "git hooks: core.hooksPath -> .githooks")
        elseif(NOT MCFCG_HOOKS_PATH STREQUAL ".githooks")
            message(WARNING
                "git hooks: core.hooksPath is '${MCFCG_HOOKS_PATH}', not '.githooks'. "
                "The tracked hooks under .githooks/ are NOT running. "
                "Fix with: git config core.hooksPath .githooks")
        endif()
    endif()
endif()

# ccache when the machine has it. The pre-push local CI builds in a fresh
# worktree every push, so without a compile cache each push recompiles HiGHS
# from scratch. Set before HiGHS is fetched: the launcher is read when a target
# is created, and HiGHS' targets are the recompile worth caching. A user-level
# ccache `base_dir` makes the worktree's paths hit; path-valued -D defines
# (MCFCG_SOURCE_DIR) are not rewritten, so keep those off widely-used targets.
# An explicit -DCMAKE_<LANG>_COMPILER_LAUNCHER (even empty) wins.
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM AND NOT DEFINED CMAKE_C_COMPILER_LAUNCHER)
    set(CMAKE_C_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
endif()
if(CCACHE_PROGRAM AND NOT DEFINED CMAKE_CXX_COMPILER_LAUNCHER)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
endif()

# HiGHS — always available as default fallback
include(FetchContent)
# Stock v1.16.1. Up to v1.15.1 we patched HiPO, which discarded a near-optimal
# solution as an "internal error" when its IPX refinement step failed on
# ill-conditioned masters (gh #36); upstream 02d5f2135, first in v1.16.0, keeps
# the HiPO status when IPX fails, so the patch is gone. RCValidation.WinnipegPath
# is the test that fails without that fix.
FetchContent_Declare(
    highs
    GIT_REPOSITORY https://github.com/ERGO-Code/HiGHS.git
    GIT_TAG v1.16.1
)
set(HIGHS_BUILD_CXX ON CACHE BOOL "" FORCE)
set(HIPO ON CACHE BOOL "" FORCE)
# HiPO's numerical backend (SuiteSparse AMD, METIS, SPARSEPAK/RCM, BLAS) ships in
# a separate "extras" library. HiGHS defaults BUILD_SHARED_EXTRAS_LIB=ON, which
# builds it as libhighs_extras.so and #defines HIGHS_SHARED_EXTRAS_LIBRARY so the
# feature set is resolved by loading that .so at runtime. Because we link HiGHS
# statically (BUILD_SHARED_LIBS OFF) and never ship/find that .so, the extras go
# unresolved at runtime. v1.15 then SILENTLY fell back to dual simplex while the
# solver was still nominally "hipo"; v1.16 logs "The following features are
# unavailable" and rejects solver=hipo, which the HiGHS backend turns into an
# error. Forcing the extras static compiles them into libhighs so HiPO is
# actually available in the CLI/tests. Verify with `mcfcg_cli --verbose-solver`:
# the HiGHS log must show "Running HiPO", not "Using dual simplex solver".
set(BUILD_SHARED_EXTRAS_LIB OFF CACHE BOOL "" FORCE)
# HiPO needs a system BLAS (gh #49), and it is found here, before HiGHS:
#  * Without one, HiGHS' own configure stops deep in its FetchContent tree with
#    a bare "Could NOT find BLAS"; this says what to install instead.
#  * The BLAS::BLAS target made here is the one HiGHS links (FindBLAS makes the
#    target only once), and the BLAS_LIBRARIES set here makes HiGHS'
#    FindHipoDeps skip find_package(OpenBLAS CONFIG). Ubuntu's
#    OpenBLASConfig.cmake (libopenblas-dev, multiarch) resolves its root one
#    level too high and names /usr/lib/lib/libopenblas.so, which broke the link.
#  * OpenBLAS is tried first, as HiGHS does: HiGHS defines HIPO_USES_OPENBLAS
#    (and calls openblas_set_num_threads) whenever an OpenBLAS search succeeds,
#    so linking another BLAS while OpenBLAS is also installed (FindBLAS's
#    vendor-less order puts MKL and FlexiBLAS first) would fail at link time.
#    An explicit -DBLA_VENDOR is left to decide.
# macOS uses Accelerate, which HiGHS finds itself.
if(NOT APPLE)
    if(NOT BLA_VENDOR)
        set(BLA_VENDOR OpenBLAS)
        find_package(BLAS QUIET)
        unset(BLA_VENDOR)
    endif()
    if(NOT BLAS_FOUND)
        find_package(BLAS QUIET)
    endif()
    if(NOT BLAS_FOUND)
        message(FATAL_ERROR
            "No BLAS found. HiGHS' interior-point solver (HiPO) needs one: "
            "install OpenBLAS (Debian/Ubuntu: `sudo apt install libopenblas-dev`) "
            "and re-run cmake.")
    endif()
    message(STATUS "BLAS for HiPO: ${BLAS_LIBRARIES}")
endif()
# HiGHS is built static, without its tests and examples. Those three switches
# are names every project shares, so they are normal variables of this
# function's scope: HiGHS (cmake_minimum_required 3.15, so option() keeps a
# normal variable, CMP0077) sees them, and a project that adds this one keeps
# its own cache values.
function(mcfcg_add_highs)
    set(BUILD_SHARED_LIBS OFF)
    set(BUILD_TESTING OFF)
    set(BUILD_EXAMPLES OFF)
    # HiGHS' own `highs` program (build/bin/highs) is scripts/benchmark_mps.py's
    # MPS baseline, built with the library so it matches it. A project that
    # adds this one links only the library, and gets neither the program nor
    # its install rule.
    if(NOT PROJECT_IS_TOP_LEVEL)
        set(BUILD_CXX_EXE OFF)
    endif()
    FetchContent_MakeAvailable(highs)
endfunction()
# HiGHS writes CMAKE_BUILD_TYPE=Release into the cache when it is empty (gh #72).
# At the top level that is how a plain `cmake -B build` builds Release. In a
# project that adds this one the cache value is put back, and mcfcg and HiGHS
# take Release's flags as plain flags of this directory. Not a Release normal
# variable: the consumer links by its own (empty) configuration, so a library
# built as another one would be looked for at the wrong path whenever a
# per-configuration output variable (CMAKE_RELEASE_POSTFIX, ...) is set, and
# HiGHS' install rules would pick the wrong file.
get_property(_multi_config GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
set(_keep_build_type OFF)
if(NOT PROJECT_IS_TOP_LEVEL AND NOT _multi_config AND NOT CMAKE_BUILD_TYPE)
    set(_keep_build_type ON)
    set(_build_type "$CACHE{CMAKE_BUILD_TYPE}")
    get_property(_build_type_help CACHE CMAKE_BUILD_TYPE PROPERTY HELPSTRING)
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${CMAKE_C_FLAGS_RELEASE}")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_RELEASE}")
endif()
mcfcg_add_highs()
if(_keep_build_type)
    set(CMAKE_BUILD_TYPE "${_build_type}" CACHE STRING "${_build_type_help}" FORCE)
endif()

# mcfcg library
# STATIC whatever BUILD_SHARED_LIBS says: it links the static HiGHS above.
add_library(mcfcg STATIC
    src/connectivity.cpp
    src/io/commalab_reader.cpp
    src/io/commalab_writer.cpp
    src/io/tntp_reader.cpp
    src/lp/highs_solver.cpp
    src/cg/path_cg.cpp
    src/cg/tree_cg.cpp
    src/source/source_lp.cpp
)
target_include_directories(mcfcg PUBLIC include)
# The headers need it, and CMAKE_CXX_STANDARD above does not reach a project
# that adds this one (FetchContent, add_subdirectory).
target_compile_features(mcfcg PUBLIC cxx_std_23)
find_package(ZLIB REQUIRED)
target_link_libraries(mcfcg PUBLIC highs ZLIB::ZLIB)

# PUBLIC so the test/CLI binaries (which compile mcfcg's header-only
# templates as part of their own TUs) also benefit from native tuning.
# Disable with -DMCFCG_NATIVE_ARCH=OFF for portable binaries.
if(MCFCG_NATIVE_ARCH AND CMAKE_CXX_COMPILER_ID MATCHES "^(GNU|Clang|AppleClang)$")
    target_compile_options(mcfcg PUBLIC -march=native)
endif()

if(MCFCG_USE_CUOPT)
    target_compile_definitions(mcfcg PUBLIC MCFCG_USE_CUOPT)
    # CUOPT_ROOT accepts either an install tree ({root}/include + {root}/lib[64])
    # or a source-tree checkout of spoorendonk/cuopt ({root}/cpp/include +
    # {root}/cpp/build). CONDA_PREFIX covers the conda-installed case (e.g.
    # a cuopt_dev env that already has runtime deps like rmm, cublas, etc.).
    # cuOpt moved its public headers from cuopt/linear_programming/ to
    # cuopt/mathematical_optimization/ during the 26.08 cycle (so the version
    # number cannot tell the layouts apart: the old delta-api fork also reports
    # 26.8.0). linear_programming/cuopt_c.h survives only as a deprecated
    # forwarding shim; this backend requires the new layout.
    find_path(CUOPT_INCLUDE_DIR cuopt/mathematical_optimization/cuopt_c.h
              HINTS ENV CUOPT_ROOT ENV CONDA_PREFIX
              PATH_SUFFIXES include cpp/include)
    find_library(CUOPT_LIBRARY cuopt
                 HINTS ENV CUOPT_ROOT ENV CONDA_PREFIX
                 PATH_SUFFIXES lib lib64 cpp/build)
    if(NOT CUOPT_INCLUDE_DIR OR NOT CUOPT_LIBRARY)
        message(FATAL_ERROR "cuOpt not found (looked for cuopt/mathematical_optimization/cuopt_c.h and libcuopt). Set CUOPT_ROOT (install prefix or spoorendonk/cuopt source checkout on delta-api-26.10), activate a conda env with cuopt installed, or set CMAKE_PREFIX_PATH.")
    endif()
    # find_path is skipped when CUOPT_INCLUDE_DIR is already set (-D on the
    # command line, or the cache of a build dir configured against an older
    # cuOpt), so check the layout explicitly.
    if(NOT EXISTS "${CUOPT_INCLUDE_DIR}/cuopt/mathematical_optimization/cuopt_c.h")
        message(FATAL_ERROR
            "CUOPT_INCLUDE_DIR=${CUOPT_INCLUDE_DIR} has no "
            "cuopt/mathematical_optimization/cuopt_c.h: it is an older cuOpt that keeps "
            "its headers under cuopt/linear_programming/ (e.g. the fork's old delta-api "
            "branch). Point it at a cuOpt with the mathematical_optimization/ layout "
            "(spoorendonk/cuopt delta-api-26.10), or clear the cached value with "
            "-UCUOPT_INCLUDE_DIR.")
    endif()
    target_sources(mcfcg PRIVATE src/lp/cuopt_solver.cpp)
    # SYSTEM so clang-tidy (the tidy-fix target) never analyzes/rewrites the
    # vendor SDK headers — a PRIVATE include let modernize-* fix-its corrupt
    # an out-of-repo header.
    target_include_directories(mcfcg SYSTEM PRIVATE ${CUOPT_INCLUDE_DIR})
    target_link_libraries(mcfcg PRIVATE ${CUOPT_LIBRARY})
    # Embed the cuOpt library's directory as a build RPATH so the executables
    # (defined below) resolve libcuopt at load time without the caller setting
    # LD_LIBRARY_PATH. From 26.10 libcuopt.so is an ld script over
    # libcuopt_{client,mathopt}.so in the same directory; those carry RPATHs
    # to their own deps (librmm / rapids_logger), so this single entry is enough. The path is
    # derived from the configure-time CUOPT_LIBRARY — nothing hardcoded here.
    get_filename_component(_cuopt_libdir "${CUOPT_LIBRARY}" DIRECTORY)
    list(APPEND CMAKE_BUILD_RPATH "${_cuopt_libdir}")
    # Emit DT_RPATH (searched BEFORE LD_LIBRARY_PATH) rather than the linker's
    # default DT_RUNPATH (searched AFTER): a stock cuOpt on the caller's
    # LD_LIBRARY_PATH (e.g. /usr/local/cuopt/lib64) lacks the delta symbols, so
    # it must not win over the fork build pinned here.
    add_link_options(-Wl,--disable-new-dtags)
    # The cuOpt backend defaults to the incremental delta C API: the CG master
    # mutates one persistent LP handle (add/delete rows & columns, resolve) every
    # iteration. It needs the fork that exports cuopt_c_delta.h (spoorendonk/cuopt,
    # epic #20). For stock (non-fork) cuOpt with the mathematical_optimization/
    # layout, set -DMCFCG_CUOPT_DELTA_API=OFF to fall back to the
    # rebuild-from-scratch path.
    if(MCFCG_CUOPT_DELTA_API)
        if(NOT EXISTS "${CUOPT_INCLUDE_DIR}/cuopt/mathematical_optimization/cuopt_c_delta.h")
            message(FATAL_ERROR
                "MCFCG_CUOPT_DELTA_API is ON (default) but cuopt_c_delta.h was not found "
                "under ${CUOPT_INCLUDE_DIR} — this looks like a stock (non-fork) cuOpt. "
                "Build the spoorendonk/cuopt fork (delta-api-26.10 branch, see epic #20), or "
                "reconfigure with -DMCFCG_CUOPT_DELTA_API=OFF to use the rebuild path. "
                "NOTE: the rebuild path recreates the entire LP every CG iteration — a "
                "SERIOUS performance degradation; the delta API is strongly recommended.")
        endif()
        target_compile_definitions(mcfcg PRIVATE MCFCG_CUOPT_DELTA_API)
    else()
        message(WARNING
            "MCFCG_CUOPT_DELTA_API=OFF: using the cuOpt rebuild-from-scratch path, which "
            "recreates the entire LP every CG iteration — SERIOUS performance degradation. "
            "Use only for stock (non-fork) cuOpt with the cuopt/mathematical_optimization/ "
            "header layout; prefer the spoorendonk/cuopt fork with the "
            "delta API left ON.")
    endif()
endif()

if(MCFCG_USE_COPT)
    target_compile_definitions(mcfcg PUBLIC MCFCG_USE_COPT)
    find_path(COPT_INCLUDE_DIR copt.h
              HINTS ENV COPT_HOME
              PATH_SUFFIXES include)
    find_library(COPT_LIBRARY copt
                 HINTS ENV COPT_HOME
                 PATH_SUFFIXES lib lib64)
    if(NOT COPT_INCLUDE_DIR OR NOT COPT_LIBRARY)
        message(FATAL_ERROR "COPT not found. Set COPT_HOME.")
    endif()
    target_sources(mcfcg PRIVATE src/lp/copt_solver.cpp)
    target_include_directories(mcfcg SYSTEM PRIVATE ${COPT_INCLUDE_DIR})
    target_link_libraries(mcfcg PRIVATE ${COPT_LIBRARY})
endif()

if(MCFCG_USE_MOSEK)
    target_compile_definitions(mcfcg PUBLIC MCFCG_USE_MOSEK)
    find_path(MOSEK_INCLUDE_DIR mosek.h
              HINTS ENV MOSEK_HOME
              PATH_SUFFIXES h)
    find_library(MOSEK_LIBRARY mosek64
                 HINTS ENV MOSEK_HOME
                 PATH_SUFFIXES bin)
    if(NOT MOSEK_INCLUDE_DIR OR NOT MOSEK_LIBRARY)
        message(FATAL_ERROR "MOSEK not found. Set MOSEK_HOME (e.g. /opt/mosek/11.0/tools/platform/linux64x86).")
    endif()
    target_sources(mcfcg PRIVATE src/lp/mosek_solver.cpp)
    target_include_directories(mcfcg SYSTEM PRIVATE ${MOSEK_INCLUDE_DIR})
    target_link_libraries(mcfcg PRIVATE ${MOSEK_LIBRARY})
    # Embed libmosek64's directory as a build RPATH so the executables resolve
    # it at load time without the caller setting LD_LIBRARY_PATH. Derived from
    # the configure-time MOSEK_LIBRARY — nothing hardcoded here.
    get_filename_component(_mosek_libdir "${MOSEK_LIBRARY}" DIRECTORY)
    list(APPEND CMAKE_BUILD_RPATH "${_mosek_libdir}")
endif()

# CLI
add_executable(mcfcg_cli src/main.cpp)
target_link_libraries(mcfcg_cli PRIVATE mcfcg)
# --version: project(VERSION), plus the commit off the release tag
# (cmake/Version.cmake), regenerated at every build of mcfcg_cli.
set(_version_args -DSOURCE_DIR=${PROJECT_SOURCE_DIR} -DVERSION=${PROJECT_VERSION}
    -DOUT=${PROJECT_BINARY_DIR}/generated/mcfcg_version.h
    -P ${PROJECT_SOURCE_DIR}/cmake/Version.cmake)
execute_process(COMMAND ${CMAKE_COMMAND} ${_version_args} COMMAND_ERROR_IS_FATAL ANY)
add_custom_target(mcfcg_version
    COMMAND ${CMAKE_COMMAND} ${_version_args}
    BYPRODUCTS ${PROJECT_BINARY_DIR}/generated/mcfcg_version.h
    VERBATIM)
add_dependencies(mcfcg_cli mcfcg_version)
target_include_directories(mcfcg_cli PRIVATE ${PROJECT_BINARY_DIR}/generated)

# Instance cleaning tool
add_executable(mcfcg_clean src/clean.cpp)
target_link_libraries(mcfcg_clean PRIVATE mcfcg)

# A project that adds this one (FetchContent, add_subdirectory) came for the
# library: it gets the two tools as targets to build by name, not in its `all`,
# and none of what follows -- the tests, GoogleTest, the docs example, the lint
# and docs gates. Those would cost it build time, add tests to its ctest, and
# take target names (cpp_example) it may use itself.
if(NOT PROJECT_IS_TOP_LEVEL)
    set_target_properties(mcfcg_cli mcfcg_clean PROPERTIES EXCLUDE_FROM_ALL ON)
    return()
endif()

# Tests
enable_testing()

# The C++ reference page's example, compiled as written: its ```cpp block is
# copied out at configure time (docs/cpp.md is a configure dependency, so an
# edit reconfigures). CLI.EndToEnd (test/python/cli_test.py) runs it on grid1.
file(READ ${PROJECT_SOURCE_DIR}/docs/cpp.md _cpp_page)
string(REGEX MATCH "```cpp\n([^`]*)```" _cpp_example "${_cpp_page}")
if(NOT CMAKE_MATCH_1)
    message(FATAL_ERROR "docs/cpp.md has no ```cpp block")
endif()
file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/cpp_example.cpp
     CONTENT "${CMAKE_MATCH_1}" @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${PROJECT_SOURCE_DIR}/docs/cpp.md)
add_executable(cpp_example ${CMAKE_CURRENT_BINARY_DIR}/cpp_example.cpp)
target_link_libraries(cpp_example PRIVATE mcfcg)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG v1.15.2
)
FetchContent_MakeAvailable(googletest)

add_executable(mcfcg_tests
    test/smoke_test.cpp
    test/connectivity_test.cpp
    test/static_map_test.cpp
    test/static_digraph_test.cpp
    test/dijkstra_test.cpp
    test/instance_test.cpp
    test/lp_solver_test.cpp
    test/path_cg_test.cpp
    test/tree_cg_test.cpp
    test/reduced_cost_test.cpp
    test/source_lp_test.cpp
    test/thread_pool_test.cpp
)
target_link_libraries(mcfcg_tests PRIVATE mcfcg GTest::gtest_main)
target_include_directories(mcfcg_tests PRIVATE include)

include(GoogleTest)
gtest_discover_tests(mcfcg_tests)

# CLI smoke tests (no source file — just invoke the binary)
add_test(NAME CLI.HelpLong COMMAND mcfcg_cli --help)
set_tests_properties(CLI.HelpLong PROPERTIES PASS_REGULAR_EXPRESSION "Usage:")
add_test(NAME CLI.HelpShort COMMAND mcfcg_cli -h)
set_tests_properties(CLI.HelpShort PROPERTIES PASS_REGULAR_EXPRESSION "Usage:")
add_test(NAME CLI.NoArgs COMMAND mcfcg_cli)
set_tests_properties(CLI.NoArgs PROPERTIES WILL_FAIL true)
add_test(NAME CLI.UnknownFlag COMMAND mcfcg_cli dummy.txt --bogus val)
set_tests_properties(CLI.UnknownFlag PROPERTIES
    PASS_REGULAR_EXPRESSION "Unknown option")
# Numeric options are parsed whole: a negative count or an out-of-range enum
# is an error naming the option, not a silent wrap or clamp.
add_test(NAME CLI.NegativeCount COMMAND mcfcg_cli dummy.txt --max-iters -1)
set_tests_properties(CLI.NegativeCount PROPERTIES
    PASS_REGULAR_EXPRESSION "option '--max-iters': '-1' is not an integer in")
add_test(NAME CLI.GpuModeOutOfRange COMMAND mcfcg_cli dummy.txt --copt-gpu-mode 3)
set_tests_properties(CLI.GpuModeOutOfRange PROPERTIES
    PASS_REGULAR_EXPRESSION "is not an integer in \\[0, 2\\]")
add_test(NAME CLI.TrailingJunk COMMAND mcfcg_cli dummy.txt --time-limit 5s)
set_tests_properties(CLI.TrailingJunk PROPERTIES
    PASS_REGULAR_EXPRESSION "is not a finite number")

# A project that adds mcfcg keeps its own CMAKE_BUILD_TYPE (test/consumer).
# Single-config generators only: the others have no CMAKE_BUILD_TYPE. The build
# directory goes first, so a changed generator cannot fail the next run, and the
# usual hints for finding BLAS and zlib are passed on.
if(NOT _multi_config)
    FetchContent_GetProperties(highs SOURCE_DIR _highs_source)
    set(_consumer_hints)
    foreach(_hint CMAKE_PREFIX_PATH CMAKE_LIBRARY_PATH CMAKE_TOOLCHAIN_FILE
                  CMAKE_OSX_SYSROOT BLA_VENDOR BLAS_ROOT ZLIB_ROOT)
        if(${_hint})
            string(REPLACE ";" "\\;" _value "${${_hint}}")
            list(APPEND _consumer_hints "-D${_hint}=${_value}")
        endif()
    endforeach()
    add_test(NAME Consumer.Clean
        COMMAND ${CMAKE_COMMAND} -E rm -rf ${CMAKE_CURRENT_BINARY_DIR}/consumer)
    add_test(NAME Consumer.Cache
        COMMAND ${CMAKE_COMMAND} -S ${PROJECT_SOURCE_DIR}/test/consumer
                -B ${CMAKE_CURRENT_BINARY_DIR}/consumer -G ${CMAKE_GENERATOR}
                -DCMAKE_BUILD_TYPE:STRING=
                -DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}
                -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
                -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
                -DFETCHCONTENT_SOURCE_DIR_HIGHS=${_highs_source}
                ${_consumer_hints})
    set_tests_properties(Consumer.Clean PROPERTIES FIXTURES_SETUP consumer)
    set_tests_properties(Consumer.Cache PROPERTIES
        FIXTURES_REQUIRED consumer TIMEOUT 300)
endif()

# Python harness tests (stdlib unittest, no new dependency). scripts/ carries the
# provenance of every committed result, and the teardown path these cover already
# cost one benchmark cell its memory measurement SILENTLY — a blank column, no
# error. The -p pattern matches the C++ `<module>_test` convention; unittest's
# default of `test*.py` would discover nothing.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME Python.Scripts
        COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${PROJECT_SOURCE_DIR}/test/python -p "*_test.py")
    # Python >= 3.12 exits 5 on an empty discovery, but 3.11 and older exit 0 --
    # a renamed file or a broken -p would pass having run nothing. Assert the
    # count too. TIMEOUT bounds the teardown paths, which wait on flush windows,
    # and covers timeout_memory_test's retries at its longest grace on a loaded
    # host (two cells of up to ~90 s each).
    set_tests_properties(Python.Scripts PROPERTIES
        TIMEOUT 600
        FAIL_REGULAR_EXPRESSION "Ran 0 tests")
    # The CLI tools end to end (test/python/cli_test.py): solves, --stats-only,
    # --write-mps and mcfcg_clean, on every LP backend compiled in. Python.Scripts
    # discovers the same file without the binaries and skips it; here a skip
    # fails, so a broken environment cannot pass having run nothing.
    set(_cli_solvers highs)
    foreach(_backend COPT CUOPT MOSEK)
        if(MCFCG_USE_${_backend})
            string(TOLOWER ${_backend} _solver)
            list(APPEND _cli_solvers ${_solver})
        endif()
    endforeach()
    list(JOIN _cli_solvers "," _cli_solvers)
    add_test(NAME CLI.EndToEnd
        COMMAND ${Python3_EXECUTABLE} -m unittest discover
                -s ${PROJECT_SOURCE_DIR}/test/python -p cli_test.py)
    set_tests_properties(CLI.EndToEnd PROPERTIES
        ENVIRONMENT "MCFCG_CLI=$<TARGET_FILE:mcfcg_cli>;MCFCG_CLEAN=$<TARGET_FILE:mcfcg_clean>;MCFCG_CPP_EXAMPLE=$<TARGET_FILE:cpp_example>;MCFCG_CLI_SOLVERS=${_cli_solvers}"
        TIMEOUT 300
        FAIL_REGULAR_EXPRESSION "Ran 0 tests;skipped")
    # Every number from runs on README.md and the docs pages (tables and
    # phrases) is generated from the committed CSVs under results/; fail when a
    # page and its CSV disagree.
    add_test(NAME Results.Table
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/scripts/results_table.py --check)
    # docs/options.md is mcfcg_cli --help word for word; scripts/options_doc.py
    # without --check rewrites it.
    add_test(NAME Options.Doc
        COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/scripts/options_doc.py
                --binary $<TARGET_FILE:mcfcg_cli> --check)
    # A seconds-long slice of the benchmark behind that table: grid1 and grid2
    # on HiGHS, both formulations, through the same harness and checker as a
    # full reproduction. The harness needs GNU time, which macOS lacks.
    if(EXISTS /usr/bin/time AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(_smoke ${CMAKE_CURRENT_BINARY_DIR}/benchmark_smoke)
        add_test(NAME Benchmark.Smoke
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/scripts/benchmark_solvers.py
                    --binary $<TARGET_FILE:mcfcg_cli> --families grid --instances grid1,grid2
                    --solvers highs --formulations path,tree --time-limit 60
                    --out ${_smoke}/results.csv --logdir ${_smoke}/logs)
        add_test(NAME Benchmark.SmokeCheck
            COMMAND ${Python3_EXECUTABLE} ${PROJECT_SOURCE_DIR}/scripts/check_reproduction.py
                    ${_smoke}/results.csv)
        set_tests_properties(Benchmark.Smoke PROPERTIES
            FIXTURES_SETUP benchmark_smoke TIMEOUT 300)
        set_tests_properties(Benchmark.SmokeCheck PROPERTIES
            FIXTURES_REQUIRED benchmark_smoke TIMEOUT 60)
    endif()
else()
    message(STATUS "Python3 interpreter not found — skipping Python.Scripts tests")
endif()

add_executable(mcfcg_integration_tests
    test/integration_test.cpp
)
target_link_libraries(mcfcg_integration_tests PRIVATE mcfcg GTest::gtest_main)
target_include_directories(mcfcg_integration_tests PRIVATE include)
target_compile_definitions(mcfcg_integration_tests PRIVATE
    MCFCG_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
)
gtest_discover_tests(mcfcg_integration_tests)

# Lint gate: clang_format and clang_tidy:<path> ctest tests, plus tidy-fix.
include(cmake/Lint.cmake)

# The documentation site builds warning-free (docs_build, label `docs`): the
# docs workflow's build, `-W` included, with `-E` re-reading every page so a
# warning in one that did not change is not lost to Sphinx's cache. It needs a
# Python with the `docs` dependency group, which `uv sync` puts in .venv (the
# push gate puts this checkout's on PATH); without one, configure fails under
# MCFCG_REQUIRE_LINT, as a missing lint tool does, and warns otherwise.
find_program(MCFCG_DOCS_PYTHON NAMES python3 python
    HINTS "${CMAKE_CURRENT_SOURCE_DIR}/.venv/bin" NAMES_PER_DIR NO_CACHE)
if(MCFCG_DOCS_PYTHON)
    execute_process(COMMAND "${MCFCG_DOCS_PYTHON}" -c
        "import furo, myst_parser, sphinx, sphinx_llms_txt, sphinxcontrib.pseudocode, sphinxext.opengraph"
        RESULT_VARIABLE _docs_python_status OUTPUT_QUIET ERROR_QUIET)
endif()
if(MCFCG_DOCS_PYTHON AND _docs_python_status EQUAL 0)
    add_test(NAME docs_build
        COMMAND "${MCFCG_DOCS_PYTHON}" -m sphinx -W -E -q -b html
            "${CMAKE_CURRENT_SOURCE_DIR}/docs" "${CMAKE_CURRENT_BINARY_DIR}/docs/html")
    set_tests_properties(docs_build PROPERTIES LABELS docs TIMEOUT 120)
else()
    if(MCFCG_REQUIRE_LINT)
        set(_docs_python_severity FATAL_ERROR)
    else()
        set(_docs_python_severity WARNING)
    endif()
    message(${_docs_python_severity} "No Python with the docs group found: docs_build is not "
                    "registered, so the gate skips the Sphinx build of docs/. "
                    "Install the group with: uv sync")
endif()
