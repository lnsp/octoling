find_package(simdjson CONFIG REQUIRED)
find_package(fmt CONFIG REQUIRED)
find_package(Boost CONFIG REQUIRED)

find_path(PCRE2_INCLUDE_DIR
    NAMES pcre2.h
    HINTS /opt/homebrew/opt/pcre2/include /opt/homebrew/include
    REQUIRED
)
find_library(PCRE2_LIBRARY
    NAMES pcre2-8
    HINTS /opt/homebrew/opt/pcre2/lib /opt/homebrew/lib
    REQUIRED
)

add_library(octoling_frontend STATIC
    tokenizer.cpp
    grammar.cpp
    server.cpp
)

target_include_directories(octoling_frontend
    SYSTEM PRIVATE
        "${PCRE2_INCLUDE_DIR}"
)

target_link_libraries(octoling_frontend
    PUBLIC
        octoling_headers
    PRIVATE
        octoling_warnings
        simdjson::simdjson
        fmt::fmt
        Boost::headers
        "${PCRE2_LIBRARY}"
)

if(OCTOLING_BUILD_TESTS)
    foreach(test_name IN ITEMS test_tokenizer test_grammar test_server)
        set(test_src "${PROJECT_SOURCE_DIR}/tests/${test_name}.cpp")
        if(EXISTS "${test_src}")
            add_executable("${test_name}" "${test_src}")
            target_compile_definitions("${test_name}"
                PRIVATE
                    OCTOLING_MODEL_DIR="${PROJECT_SOURCE_DIR}/model"
            )
            target_link_libraries("${test_name}"
                PRIVATE
                    octoling_frontend
                    octoling_warnings
                    simdjson::simdjson
                    fmt::fmt
                    Boost::headers
            )
            add_test(NAME "${test_name}" COMMAND "${test_name}")
        endif()
    endforeach()
endif()
