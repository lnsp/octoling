add_library(octoling_scheduler STATIC
    thermal_cruise.cpp
    scheduler.cpp
    backend_adapter.cpp
)

target_link_libraries(octoling_scheduler
    PUBLIC
        octoling_headers
        octoling_metal
    PRIVATE
        octoling_warnings
)

# Link octoling_frontend automatically when present so Scheduler uses real
# GrammarMatcher and Tokenizer token decoding natively.
if(TARGET octoling_frontend)
    target_link_libraries(octoling_scheduler PUBLIC octoling_frontend)
    target_compile_definitions(octoling_scheduler PUBLIC OCTOLING_HAS_FRONTEND=1)
endif()

if(OCTOLING_BUILD_TESTS)
    if(EXISTS "${PROJECT_SOURCE_DIR}/tests/test_thermal_cruise.cpp")
        add_executable(test_thermal_cruise
            "${PROJECT_SOURCE_DIR}/tests/test_thermal_cruise.cpp"
        )
        target_link_libraries(test_thermal_cruise
            PRIVATE
                octoling_scheduler
                octoling_warnings
        )
        add_test(NAME test_thermal_cruise COMMAND test_thermal_cruise)
    endif()

    if(EXISTS "${PROJECT_SOURCE_DIR}/tests/test_scheduler.cpp")
        add_executable(test_scheduler
            "${PROJECT_SOURCE_DIR}/tests/test_scheduler.cpp"
        )
        target_link_libraries(test_scheduler
            PRIVATE
                octoling_scheduler
                octoling_warnings
        )
        target_compile_definitions(test_scheduler PRIVATE OCTOLING_SOURCE_DIR="${PROJECT_SOURCE_DIR}")
        add_test(NAME test_scheduler COMMAND test_scheduler)
    endif()
endif()
