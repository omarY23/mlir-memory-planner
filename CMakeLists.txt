cmake_minimum_required(VERSION 3.16)
project(MemoryPlanner LANGUAGES CXX)

add_library(planner STATIC src/memory_planning/MemoryPlanner.cpp)
target_include_directories(planner PUBLIC src/memory_planning)
target_compile_features(planner PUBLIC cxx_std_17)

add_executable(planner-demo examples/main.cpp)
target_link_libraries(planner-demo PRIVATE planner)

set(LOCAL_LLVM "${CMAKE_CURRENT_SOURCE_DIR}/build/llvm/Library")
list(PREPEND CMAKE_PREFIX_PATH "${LOCAL_LLVM}")
# LLVM's Windows package resolves the DIA SDK using this variable.
if(CMAKE_GENERATOR_INSTANCE AND NOT DEFINED ENV{VSINSTALLDIR})
    set(ENV{VSINSTALLDIR} "${CMAKE_GENERATOR_INSTANCE}")
endif()
find_package(MLIR CONFIG QUIET)
if(MLIR_FOUND)
    add_executable(memory-opt
        tools/memory-opt.cpp
        src/lifetime_analysis/LifetimeAnalysis.cpp
        src/mlir_passes/MemoryPlanningPass.cpp
    )
    target_include_directories(memory-opt PRIVATE src/lifetime_analysis src/mlir_passes)
    target_include_directories(memory-opt SYSTEM PRIVATE ${MLIR_INCLUDE_DIRS} ${LLVM_INCLUDE_DIRS})
    target_link_libraries(memory-opt PRIVATE planner MLIRParser MLIRFuncDialect
        MLIRMemRefDialect MLIRArithDialect MLIRLinalgDialect MLIRPass)
    if(MSVC)
        target_compile_options(memory-opt PRIVATE /bigobj /Zc:__cplusplus)
        foreach(dll zlib zstd libzstd libxml2 iconv liblzma)
            if(EXISTS "${LOCAL_LLVM}/bin/${dll}.dll")
                add_custom_command(TARGET memory-opt POST_BUILD COMMAND ${CMAKE_COMMAND}
                    -E copy_if_different "${LOCAL_LLVM}/bin/${dll}.dll" "$<TARGET_FILE_DIR:memory-opt>")
            endif()
        endforeach()
    endif()
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(planner-tests tests/MemoryPlannerTests.cpp)
    target_link_libraries(planner-tests PRIVATE planner)
    add_test(NAME planner-tests COMMAND planner-tests)
    if(TARGET memory-opt)
        add_test(NAME mlp-report COMMAND memory-opt "${CMAKE_CURRENT_SOURCE_DIR}/examples/simple_mlp.mlir")
        set_tests_properties(mlp-report PROPERTIES PASS_REGULAR_EXPRESSION
            "A +8 +1-5 +0.*B +8 +4-8 +1.*C +8 +6-9 +0.*24 bytes.*16 bytes.*33.33%")
    endif()

    find_program(MLIR_OPT mlir-opt HINTS "${CMAKE_CURRENT_SOURCE_DIR}/build/llvm/Library/bin")
    if(MLIR_OPT)
        find_package(Python3 COMPONENTS Interpreter QUIET)
        find_program(MLIR_RUNNER mlir-cpu-runner HINTS "${LOCAL_LLVM}/bin")
        if(TARGET memory-opt AND Python3_Interpreter_FOUND AND MLIR_RUNNER)
            add_test(NAME mlp-rewrite COMMAND Python3::Interpreter
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/check_rewrite.py"
                "$<TARGET_FILE:memory-opt>" "${MLIR_OPT}" "${MLIR_RUNNER}"
                "${CMAKE_CURRENT_SOURCE_DIR}/examples/simple_mlp.mlir")
        endif()
        add_test(NAME mlp-to-loops COMMAND "${MLIR_OPT}"
            "${CMAKE_CURRENT_SOURCE_DIR}/examples/simple_mlp.mlir"
            --convert-linalg-to-loops -o "${CMAKE_CURRENT_BINARY_DIR}/loops.mlir")
    else()
        message(STATUS "mlir-opt unavailable; skipping mlp-to-loops test")
    endif()
endif()
