cmake_minimum_required(VERSION 3.20)
project(RLMind LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
if (NOT CMAKE_BUILD_TYPE)
	set(CMAKE_BUILD_TYPE RelWithDebInfo)
endif()

# Release C runtime in every config, Python and the Rust lib both use it
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreadedDLL")

# RLMind.exe embeds Python and is Windows only. Linux (modal_app.py) just builds the _sim module
if (WIN32)
	find_package(Python 3.11 COMPONENTS Interpreter Development.Module Development.Embed REQUIRED)
else()
	find_package(Python 3.11 COMPONENTS Interpreter Development.Module REQUIRED)
endif()
execute_process(
	COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
	OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)
execute_process(
	COMMAND "${Python_EXECUTABLE}" -c "import sys; print(sys.base_prefix)"
	OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE PYTHON_HOME)
file(TO_CMAKE_PATH "${PYTHON_HOME}" PYTHON_HOME)

# RocketSim v3 (Rust) plus the C functions in sim/rocketsim/bridge.rs, built by cargo
file(GLOB_RECURSE ROCKETSIM_SRC CONFIGURE_DEPENDS "RocketSim/src/*.rs")
if (WIN32)
	set(BRIDGE_LIB "${CMAKE_BINARY_DIR}/cargo/release/rsbridge.lib")
	set(BRIDGE_DEPS ntdll userenv ws2_32 dbghelp)
else()
	set(BRIDGE_LIB "${CMAKE_BINARY_DIR}/cargo/release/librsbridge.a")
	set(BRIDGE_DEPS pthread ${CMAKE_DL_LIBS} m)
endif()
add_custom_command(
	OUTPUT "${BRIDGE_LIB}"
	COMMAND cargo build --release --locked --manifest-path "${CMAKE_SOURCE_DIR}/sim/rocketsim/Cargo.toml" --target-dir "${CMAKE_BINARY_DIR}/cargo"
	DEPENDS ${ROCKETSIM_SRC} RocketSim/Cargo.toml sim/rocketsim/bridge.rs sim/rocketsim/Cargo.toml sim/rocketsim/Cargo.lock
	USES_TERMINAL)
add_custom_target(rsbridge DEPENDS "${BRIDGE_LIB}")

# The game side, as the python module sim/_sim.pyd or .so (the last config built is the one used)
file(GLOB_RECURSE SIM_SRC CONFIGURE_DEPENDS "sim/*.cpp" "sim/*.h")
list(REMOVE_ITEM SIM_SRC "${CMAKE_SOURCE_DIR}/sim/RLMind.cpp")
if (WIN32)
	nanobind_add_module(_sim NOMINSIZE ${SIM_SRC})
else()
	# LTO inlines the small out-of-line Vec ops that TimeToPos is hot on
	nanobind_add_module(_sim NOMINSIZE LTO ${SIM_SRC})
endif()
add_dependencies(_sim rsbridge)
target_link_libraries(_sim PRIVATE "${BRIDGE_LIB}" ${BRIDGE_DEPS})
set_target_properties(_sim PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_SOURCE_DIR}/sim")

if (MSVC)
	# Full inlining, link-time code generation and AVX2 for the game code (RelWithDebInfo's
	# default is /Ob1, so cl warns D9025 about overriding it). /fp stays at the default
	# /fp:precise: /fp:fast or /fp:contract would change the simulation's results
	target_compile_options(_sim PRIVATE "$<$<NOT:$<CONFIG:Debug>>:/Ob3;/GL;/arch:AVX2>")
	target_link_options(_sim PRIVATE "$<$<NOT:$<CONFIG:Debug>>:/LTCG;/INCREMENTAL:NO;/OPT:REF;/OPT:ICF>")

	# Profile-guided build of _sim, driven by build_pgo.bat in its own build dir: "gen" links an
	# instrumented module, "use" relinks with what the training workload recorded
	if (RLMIND_PGO STREQUAL "gen")
		target_link_options(_sim PRIVATE "/GENPROFILE:PGD=${CMAKE_BINARY_DIR}/_sim.pgd")
	elseif (RLMIND_PGO STREQUAL "use")
		target_link_options(_sim PRIVATE "/USEPROFILE:PGD=${CMAKE_BINARY_DIR}/_sim.pgd")
	endif()
endif()

if (WIN32)
	# RLMind.exe, starts Python and runs main.py
	add_executable(RLMind sim/RLMind.cpp)
	target_link_libraries(RLMind PRIVATE Python::Python)
	target_compile_definitions(RLMind PRIVATE
		"PYTHON_HOME=L\"${PYTHON_HOME}\""
		"PYTHON_EXE=L\"${Python_EXECUTABLE}\"")
	add_dependencies(RLMind _sim)

	# Copy the Python DLLs next to RLMind.exe so it starts without them being on PATH
	file(GLOB PYTHON_DLLS "${Python_RUNTIME_LIBRARY_DIRS}/python*.dll")
	add_custom_command(TARGET RLMind POST_BUILD
		COMMAND ${CMAKE_COMMAND} -E copy_if_different ${PYTHON_DLLS} "$<TARGET_FILE_DIR:RLMind>")
endif()
