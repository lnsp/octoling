# Helper function to wire all available octoling library targets cleanly into a CLI binary.
# Note: octoling_metal and octoling_headers are propagated PUBLIC from octoling_scheduler.
function(octoling_link_cli_deps target_name)
    target_link_libraries(${target_name}
        PRIVATE
            octoling_scheduler
            octoling_warnings
    )

    if(TARGET octoling_frontend)
        target_link_libraries(${target_name} PRIVATE octoling_frontend)
        target_compile_definitions(${target_name} PRIVATE OCTOLING_HAS_FRONTEND=1)
    endif()

    if(TARGET octoling_ink5)
        target_link_libraries(${target_name} PRIVATE octoling_ink5)
        target_compile_definitions(${target_name} PRIVATE OCTOLING_HAS_INK5=1)
    endif()

    if(TARGET octoling_kv_radix)
        target_link_libraries(${target_name} PRIVATE octoling_kv_radix)
        target_compile_definitions(${target_name} PRIVATE OCTOLING_HAS_KV_RADIX=1)
    endif()

    if(TARGET octoling_ane)
        target_link_libraries(${target_name} PRIVATE octoling_ane)
        target_compile_definitions(${target_name} PRIVATE OCTOLING_HAS_ANE=1)
    endif()

    if(TARGET octoling_engine)
        target_link_libraries(${target_name} PRIVATE octoling_engine)
        target_compile_definitions(${target_name} PRIVATE OCTOLING_HAS_ENGINE=1)
    endif()
endfunction()

if(TARGET octoling_scheduler)
    add_executable(octoling
        octoling.cpp
    )
    octoling_link_cli_deps(octoling)

    add_executable(octoling_bench
        octoling_bench.cpp
    )
    octoling_link_cli_deps(octoling_bench)
endif()
