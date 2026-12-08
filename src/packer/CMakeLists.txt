find_package(simdjson CONFIG REQUIRED)
find_package(fmt CONFIG REQUIRED)

add_library(octoling_ink5 STATIC
    ink5_packer.cpp
    ink5_loader.cpp
)

target_link_libraries(octoling_ink5
    PUBLIC
        octoling_headers
    PRIVATE
        octoling_warnings
        simdjson::simdjson
        fmt::fmt
)

add_executable(ink5_pack
    ink5_packer.cpp
    ink5_loader.cpp
)
target_compile_definitions(ink5_pack PRIVATE INK5_PACK_CLI_MAIN=1)
target_link_libraries(ink5_pack
    PRIVATE
        octoling_headers
        octoling_warnings
        simdjson::simdjson
        fmt::fmt
)

if(OCTOLING_BUILD_TESTS AND EXISTS "${CMAKE_SOURCE_DIR}/tests/test_ink5.cpp")
    add_executable(test_ink5
        "${CMAKE_SOURCE_DIR}/tests/test_ink5.cpp"
    )
    target_link_libraries(test_ink5
        PRIVATE
            octoling_ink5
            octoling_warnings
            simdjson::simdjson
            fmt::fmt
    )
    target_compile_definitions(test_ink5 PRIVATE OCTOLING_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
    add_test(NAME test_ink5 COMMAND test_ink5)
endif()
