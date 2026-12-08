add_library(octoling_metal STATIC
    metal4_device.mm
    metal4_compiler.mm
    metal4_command.mm
    metal4_io.mm
)

target_link_libraries(octoling_metal
    PUBLIC
        octoling_headers
    PRIVATE
        octoling_warnings
        "-framework Metal"
        "-framework Foundation"
)

target_compile_options(octoling_metal
    PRIVATE
        -fobjc-arc
)

if(OCTOLING_BUILD_TESTS AND EXISTS "${PROJECT_SOURCE_DIR}/tests/test_metal4_hal.cpp")
    add_executable(test_metal4_hal
        "${PROJECT_SOURCE_DIR}/tests/test_metal4_hal.cpp"
    )
    target_link_libraries(test_metal4_hal
        PRIVATE
            octoling_metal
            octoling_warnings
    )
    add_test(NAME test_metal4_hal COMMAND test_metal4_hal)
endif()
