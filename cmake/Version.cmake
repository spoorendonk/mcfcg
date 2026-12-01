# cmake -DSOURCE_DIR=<repo> -DVERSION=<project version> -DOUT=<header> -P Version.cmake
#
# Writes OUT, the header mcfcg_cli's --version prints from, shaped like the docs
# site's label (docs/conf.py) but from project(VERSION), not the last tag, and
# with no `v`: VERSION on the release tag v<VERSION>, otherwise
# VERSION+ (<short commit>), and VERSION alone without a git checkout of its
# own (a tarball, or a copy inside another repository). CMakeLists.txt runs it
# at configure time, so the clang-tidy tests find the header in a fresh build
# tree, and before every build of mcfcg_cli, so a new commit shows without a
# reconfigure. OUT is rewritten only when its text changes, so an unchanged
# commit recompiles nothing.
set(_version "${VERSION}")
find_package(Git QUIET)
if(GIT_FOUND AND EXISTS "${SOURCE_DIR}/.git")
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" -C "${SOURCE_DIR}" describe --tags --exact-match
                --match "v${VERSION}" HEAD
        RESULT_VARIABLE _off_tag OUTPUT_QUIET ERROR_QUIET)
    if(_off_tag)
        execute_process(
            COMMAND "${GIT_EXECUTABLE}" -C "${SOURCE_DIR}" rev-parse --short HEAD
            RESULT_VARIABLE _rc OUTPUT_VARIABLE _commit
            OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
        if(_rc EQUAL 0 AND _commit)
            set(_version "${VERSION}+ (${_commit})")
        endif()
    endif()
endif()
set(_text "#pragma once\n#define MCFCG_VERSION \"${_version}\"\n")
set(_old "")
if(EXISTS "${OUT}")
    file(READ "${OUT}" _old)
endif()
if(NOT _old STREQUAL _text)
    file(WRITE "${OUT}" "${_text}")
endif()
