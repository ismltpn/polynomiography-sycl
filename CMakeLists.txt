# compiler
cmake_minimum_required(VERSION 3.20)
if(NOT DEFINED CMAKE_CXX_COMPILER)
    set(CMAKE_CXX_COMPILER "icpx")
endif()
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
project(PolynomiographySycl CXX C)

# core
find_package(IntelSYCL REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)

add_library(PolynomiographyCore SHARED 
    core/src/Scene.cpp
    core/src/Render.cpp
    external/lodepng/lodepng.cpp
    core/src/FractalEngine.cpp
    core/src/DefaultComputeBuffer.cpp
    core/src/DefaultComputeBuffer.hpp
    core/include/Complex.hpp
    core/include/FractalEngine.hpp
    core/include/ComputeBuffer.hpp
    core/include/math/Polynomial.hpp
    core/include/methods/iter/NewtonMethod.hpp
)
target_include_directories(PolynomiographyCore PUBLIC 
    "${CMAKE_SOURCE_DIR}/core/include"
    PRIVATE external/json external/eigen external/lodepng
)
target_compile_options(PolynomiographyCore PUBLIC -fsycl)
target_link_options(PolynomiographyCore PUBLIC -fsycl)
target_link_libraries(PolynomiographyCore PUBLIC OpenMP::OpenMP_CXX)

file(GLOB_RECURSE PROJECT_SOURCES CONFIGURE_DEPENDS core/*.cpp core/*.hpp gui/*.cpp gui/*.hpp cli/*.cpp tests/*.cpp)
execute_process(COMMAND git symbolic-ref -q HEAD WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    OUTPUT_VARIABLE SOURCE_REF OUTPUT_STRIP_TRAILING_WHITESPACE)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${PROJECT_SOURCES})
if(EXISTS "${CMAKE_SOURCE_DIR}/.git/HEAD")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_SOURCE_DIR}/.git/HEAD"
        "${CMAKE_SOURCE_DIR}/.git/index" "${CMAKE_SOURCE_DIR}/.git/${SOURCE_REF}")
endif()
execute_process(COMMAND git rev-parse --short=12 HEAD WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    OUTPUT_VARIABLE SOURCE_REVISION OUTPUT_STRIP_TRAILING_WHITESPACE)
execute_process(COMMAND git diff --quiet HEAD WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" RESULT_VARIABLE SOURCE_DIRTY)
if(NOT SOURCE_REVISION)
    set(SOURCE_REVISION unknown)
endif()
if(SOURCE_DIRTY)
    set(SOURCE_DIRTY 1)
endif()
target_compile_definitions(PolynomiographyCore PRIVATE POLYNOMIOGRAPHY_REVISION="${SOURCE_REVISION}"
    POLYNOMIOGRAPHY_DIRTY=${SOURCE_DIRTY} POLYNOMIOGRAPHY_BUILD_TYPE="${CMAKE_BUILD_TYPE}")

# gui
## deps
find_package(glfw3 REQUIRED)
find_package(OpenGL REQUIRED)

### glad
set(GLAD_SOURCES_DIR "${CMAKE_SOURCE_DIR}/external/glad/")
add_subdirectory("${GLAD_SOURCES_DIR}/cmake" glad_cmake)
glad_add_library(glad_gl_core_45 REPRODUCIBLE API gl:core=4.5)

### imgui
set(IMGUI_DIR "${CMAKE_SOURCE_DIR}/external/imgui")
file(GLOB IMGUI_CORE_SOURCES "${IMGUI_DIR}/*.cpp")
set(IMGUI_BACKENDS 
    "${IMGUI_DIR}/backends/imgui_impl_glfw.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp"
)
add_library(imgui STATIC ${IMGUI_CORE_SOURCES} ${IMGUI_BACKENDS})
target_include_directories(imgui PUBLIC ${IMGUI_DIR} ${IMGUI_DIR}/backends)
target_link_libraries(imgui glfw OpenGL::GL)

## app

set(APP_GUI_DIR ${CMAKE_SOURCE_DIR}/gui)
add_executable(PolynomiographyGui ${APP_GUI_DIR}/main.cpp ${APP_GUI_DIR}/Application.cpp ${APP_GUI_DIR}/GLRenderer.cpp)
target_include_directories(PolynomiographyGui PRIVATE "${APP_GUI_DIR}" "${DPCPP_INCLUDE_DIR}" external/lodepng)
target_link_libraries(PolynomiographyGui PRIVATE
    PolynomiographyCore
    imgui
    glfw
    glad_gl_core_45
    OpenGL::GL)

include(CTest)
if(BUILD_TESTING)
    add_executable(MethodTests tests/Methods.cpp)
    target_link_libraries(MethodTests PRIVATE PolynomiographyCore)
    target_compile_options(MethodTests PRIVATE -UNDEBUG)
    add_test(NAME methods COMMAND MethodTests)
    add_executable(PolynomialTests tests/Polynomial.cpp)
    target_link_libraries(PolynomialTests PRIVATE PolynomiographyCore)
    add_test(NAME polynomial COMMAND PolynomialTests)
    find_package(Python3 3.11 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME benchmark-tools
            COMMAND ${Python3_EXECUTABLE} "${CMAKE_SOURCE_DIR}/benchmarks/test_tools.py")
    endif()
endif()
if(BUILD_TESTING)
    add_executable(SceneTests tests/Scenes.cpp)
    target_include_directories(SceneTests PRIVATE external/lodepng)
    target_link_libraries(SceneTests PRIVATE PolynomiographyCore)
    target_compile_options(SceneTests PRIVATE -UNDEBUG)
    add_test(NAME scenes COMMAND SceneTests)
endif()

add_executable(PolynomiographyCli cli/main.cpp cli/Benchmarks.cpp)
target_link_libraries(PolynomiographyCli PRIVATE PolynomiographyCore)
target_include_directories(PolynomiographyCli PRIVATE external/json)
target_compile_definitions(PolynomiographyCli PRIVATE POLYNOMIOGRAPHY_REVISION="${SOURCE_REVISION}"
    POLYNOMIOGRAPHY_DIRTY=${SOURCE_DIRTY} POLYNOMIOGRAPHY_BUILD_TYPE="${CMAKE_BUILD_TYPE}")
