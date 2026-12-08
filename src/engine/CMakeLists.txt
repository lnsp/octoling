add_library(octoling_engine STATIC
    pipeline_registry.cpp
    lora_adapter.cpp
    target_graph.cpp
    dspark_loop.cpp
)

target_link_libraries(octoling_engine
    PUBLIC
        octoling_metal
        octoling_headers
    PRIVATE
        octoling_warnings
)

if(OCTOLING_BUILD_TESTS AND EXISTS "${PROJECT_SOURCE_DIR}/tests/test_target_graph.cpp")
    add_executable(test_target_graph
        "${PROJECT_SOURCE_DIR}/tests/test_target_graph.cpp"
    )
    target_link_libraries(test_target_graph
        PRIVATE
            octoling_engine
            octoling_warnings
    )
    add_test(NAME test_target_graph COMMAND test_target_graph)
endif()

if(OCTOLING_BUILD_TESTS AND EXISTS "${PROJECT_SOURCE_DIR}/tests/test_lora.cpp")
    add_executable(test_lora
        "${PROJECT_SOURCE_DIR}/tests/test_lora.cpp"
    )
    target_compile_definitions(test_lora
        PRIVATE
            OCTOLING_SOURCE_DIR="${PROJECT_SOURCE_DIR}"
    )
    target_link_libraries(test_lora
        PRIVATE
            octoling_engine
            octoling_warnings
    )
    add_test(NAME test_lora COMMAND test_lora)
endif()
