add_library(octoling_kv_radix STATIC
    kv_cache.cpp
    radix_pool.cpp
    nvme_snapshot.cpp
)

target_link_libraries(octoling_kv_radix
    PUBLIC
        octoling_headers
        octoling_metal
    PRIVATE
        octoling_warnings
)

if(OCTOLING_BUILD_TESTS AND EXISTS "${PROJECT_SOURCE_DIR}/tests/test_kv_radix.cpp")
    add_executable(test_kv_radix
        "${PROJECT_SOURCE_DIR}/tests/test_kv_radix.cpp"
    )
    target_link_libraries(test_kv_radix
        PRIVATE
            octoling_kv_radix
            octoling_warnings
    )
    add_test(NAME test_kv_radix COMMAND test_kv_radix)
endif()
