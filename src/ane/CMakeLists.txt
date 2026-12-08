add_library(octoling_ane STATIC
    ane_vit.mm
)

target_link_libraries(octoling_ane
    PUBLIC
        octoling_headers
        octoling_metal
    PRIVATE
        octoling_warnings
        "-framework CoreML"
        "-framework CoreVideo"
        "-framework IOSurface"
        "-framework Metal"
        "-framework Foundation"
)

target_compile_options(octoling_ane
    PRIVATE
        -fobjc-arc
)

if(OCTOLING_BUILD_TESTS AND EXISTS "${PROJECT_SOURCE_DIR}/tests/test_ane_vit.cpp")
    add_executable(test_ane_vit
        "${PROJECT_SOURCE_DIR}/tests/test_ane_vit.cpp"
    )
    target_link_libraries(test_ane_vit
        PRIVATE
            octoling_ane
            octoling_warnings
    )
    add_test(NAME test_ane_vit COMMAND test_ane_vit)
endif()
