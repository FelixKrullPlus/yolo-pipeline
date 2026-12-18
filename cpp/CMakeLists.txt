cmake_minimum_required(VERSION 3.16)
project(yolo_trt CXX)

# 没有指定构建类型时用 Release（-O3）。不开优化，前处理会慢十几倍
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON) # 给 clangd 用

# TensorRT 的头文件来自 GitHub，库文件用 trt 环境里 pip 装的，两边版本都是 10.13.3
set(TRT_INCLUDE $ENV{HOME}/opt/tensorrt-10.13.3/include)
set(TRT_ENV $ENV{HOME}/miniconda3/envs/trt)
set(SITE ${TRT_ENV}/lib/python3.10/site-packages)

# 每个程序都要同样的头文件和库，用循环写一遍就行
foreach(name load_engine infer detect detect_all bench)
    add_executable(${name} ${name}.cpp)
    target_compile_options(${name} PRIVATE -Wall)

    # 头文件在哪。SYSTEM = 当成系统头文件，不显示它们自己的警告
    target_include_directories(${name} SYSTEM PRIVATE
        ${TRT_INCLUDE}
        ${SITE}/nvidia/cuda_runtime/include
        ${TRT_ENV}/targets/x86_64-linux/include)

    # 链接哪些库：TensorRT 和 CUDA
    target_link_libraries(${name} PRIVATE
        ${SITE}/tensorrt_libs/libnvinfer.so.10
        ${SITE}/nvidia/cuda_runtime/lib/libcudart.so.12)
endforeach()

# 只处理数字，什么库都不需要
foreach(name decode corners)
    add_executable(${name} ${name}.cpp)
    target_compile_options(${name} PRIVATE -Wall)
endforeach()

# preprocess 只处理图片，用 OpenCV，不需要 TensorRT
find_package(OpenCV REQUIRED)
add_executable(preprocess preprocess.cpp)
target_compile_options(preprocess PRIVATE -Wall)
target_link_libraries(preprocess PRIVATE ${OpenCV_LIBS})

# 这几个两样都要：上面的循环已经链接了 TensorRT，这里再加上 OpenCV
foreach(name detect detect_all bench)
    target_link_libraries(${name} PRIVATE ${OpenCV_LIBS})
endforeach()
