# compiler
cmake_minimum_required(VERSION 3.20)
if(NOT DEFINED CMAKE_CXX_COMPILER)
    set(CMAKE_CXX_COMPILER "icpx")
endif()
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
project(PolynomiographySycl CXX)

# deps
find_package(glfw3 REQUIRED)
find_package(OpenGL REQUIRED)

# imgui
set(IMGUI_DIR "${CMAKE_SOURCE_DIR}/external/imgui")
file(GLOB IMGUI_CORE_SOURCES "${IMGUI_DIR}/*.cpp")
set(IMGUI_BACKENDS 
    "${IMGUI_DIR}/backends/imgui_impl_glfw.cpp"
    "${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp"
)
add_library(imgui STATIC ${IMGUI_CORE_SOURCES} ${IMGUI_BACKENDS})
target_include_directories(imgui PUBLIC ${IMGUI_DIR} ${IMGUI_DIR}/backends)
target_link_libraries(imgui glfw OpenGL::GL)

# app
add_executable(PolynomiographySycl src/main.cpp)
target_compile_options(PolynomiographySycl PRIVATE -fsycl)
target_link_options(PolynomiographySycl PRIVATE -fsycl)
target_link_libraries(PolynomiographySycl PRIVATE imgui)
