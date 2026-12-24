cmake_minimum_required(VERSION 3.25)
project(x86recomp LANGUAGES C CXX ASM)  # ASM: runtime/platform_fiber.S
if(APPLE)
  enable_language(OBJCXX)  # gfx/metal_device.mm
endif()

# Static recompilation of 32-bit x86 Windows games to native programs: the
# lifter (build-time tool), the x87 model, and the runtime with its Win32/
# DirectX/Miles HLE. A game project pulls this in with add_subdirectory()
# and links the parts its EXE imports; see README.md.

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# iOS / tvOS: the runtime and the game only (the lifter and the tests run on
# the Mac that builds them); dependencies come from an iOS prefix
# (RECOMP_IOS_PREFIX: SDL3 as a dylib, FFmpeg, glslang, SPIRV-Cross), the
# shader tools from the host.
if(CMAKE_SYSTEM_NAME MATCHES "^(iOS|tvOS)$")
  set(RECOMP_IOS ON CACHE INTERNAL "")
else()
  set(RECOMP_IOS OFF CACHE INTERNAL "")
endif()

include(FetchContent)

find_package(SDL3 REQUIRED CONFIG)
find_package(Threads REQUIRED)
find_package(PkgConfig REQUIRED)
# ffmpeg (LGPL, linked dynamically): MP3 for Miles streams, Bink movies.
pkg_check_modules(FFMPEG IMPORTED_TARGET
  libavformat libavcodec libavutil libswscale)
# A static ffmpeg's .pc lists "-framework X" as two options; CMake drops
# repeated options, which leaves "-framework A B C" on the link line (a
# reconfigure then fails to link). Keep each pair together.
if(TARGET PkgConfig::FFMPEG)
  get_target_property(_ff_opts PkgConfig::FFMPEG INTERFACE_LINK_OPTIONS)
  if(_ff_opts)
    set(_ff_fixed "")
    set(_ff_framework OFF)
    foreach(_o IN LISTS _ff_opts)
      if(_ff_framework)
        list(APPEND _ff_fixed "SHELL:-framework ${_o}")
        set(_ff_framework OFF)
      elseif(_o STREQUAL "-framework")
        set(_ff_framework ON)
      else()
        list(APPEND _ff_fixed "${_o}")
      endif()
    endforeach()
    set_target_properties(PkgConfig::FFMPEG PROPERTIES INTERFACE_LINK_OPTIONS "${_ff_fixed}")
  endif()
endif()
if(APPLE)
  set(_llvm_default "/opt/homebrew/opt/llvm@22")  # Homebrew
else()
  set(_llvm_default "/usr/lib/llvm/22")
endif()
set(RECOMP_LLVM_ROOT "${_llvm_default}" CACHE PATH
    "LLVM install with include/llvm/Demangle and libLLVMDemangle.a in lib64 or lib")
# dxvk-native (d3d9 only, SDL3 WSI) for the D3D7 HLE's d3d9 backend. The
# game project sets the default; recomp_d3d7 exists only when it is set.
set(DXVK_NATIVE_DIR "" CACHE PATH "dxvk-native install prefix")

# Where the unwinder cannot leave a signal frame (macOS), a guest exception
# raised by a fault is rethrown as if the faulting instruction had made a
# call (runtime/platform.h); that needs a frame record in every function
# that can fault on guest memory, leaf functions included.
if(APPLE)
  set(RECOMP_FAULT_FRAME_FLAGS -fno-omit-frame-pointer -mno-omit-leaf-frame-pointer
      CACHE INTERNAL "")
else()
  set(RECOMP_FAULT_FRAME_FLAGS "" CACHE INTERNAL "")
endif()

# For the helper functions below, which run in the game project's scope.
set(RECOMP_ROOT "${CMAKE_CURRENT_SOURCE_DIR}" CACHE INTERNAL "")

# The runtime, the HLE modules and their helpers are shared libraries
# (ARCHITECTURE.md "Game projects"): one copy of their state, and a change
# to one rebuilds only that library. Their thread-locals use the
# initial-exec model: the fault handler reads them, and a general-dynamic
# access can allocate. --no-undefined holds Linux to what macOS requires
# of a dylib: everything it uses comes from the libraries it links.
add_compile_options(-ftls-model=initial-exec)
if(NOT APPLE)
  string(APPEND CMAKE_SHARED_LINKER_FLAGS " -Wl,--no-undefined")
endif()

# Guest address space + PE mapping, and logging (runtime/log.h). Shared by
# the runtime, the x87 model and the lifter.
add_library(recomp_image SHARED
  src/runtime/guest_memory.cpp
  src/runtime/pe_image.cpp
  src/runtime/unwind.cpp
  src/runtime/log.cpp)
target_include_directories(recomp_image PUBLIC src)
target_compile_features(recomp_image PUBLIC cxx_std_20)

# --- x87 and SSE models (SoftFloat 3e) ---------------------------------
include(cmake/softfloat.cmake)  # defines target `softfloat`
include(cmake/coremath.cmake)  # defines target `coremath`
add_library(recomp_x87 SHARED src/runtime/x87.cpp src/runtime/sse.cpp)
target_include_directories(recomp_x87 PUBLIC src)
target_compile_features(recomp_x87 PUBLIC cxx_std_20)
target_link_libraries(recomp_x87 PRIVATE softfloat recomp_image)
# Every x87 instruction of the game runs through these: always optimise
# (an -O0 debug build made float-heavy scenes several times slower).
# No stack protector: its canary check sat in every hot x87 helper.
# Code that runs the x87 model's host-double paths (x87.h) is built with
# RECOMP_X87_FP_FLAGS: binary64 as written, never contracted into FMA.
set(RECOMP_X87_FP_FLAGS -ffp-contract=off -fno-fast-math CACHE INTERNAL "")
target_compile_options(recomp_x87 PRIVATE -O2 -fno-stack-protector
                       ${RECOMP_X87_FP_FLAGS} ${RECOMP_FAULT_FRAME_FLAGS})
target_compile_options(softfloat PRIVATE -O2)
# ----------------------------------------------------------------------

# Lifter (build-time tool): x86-32 machine code -> C++.
if(NOT RECOMP_IOS)
  add_subdirectory(tools/lifter)
endif()

# Runtime core and the Win32 HLE. HLE handlers register themselves from
# static initialisers, which run when their library is loaded.
add_library(recomp_runtime SHARED
  src/runtime/dispatch.cpp
  src/runtime/pacing.cpp
  src/runtime/perf.cpp
  src/runtime/platform.cpp
  src/runtime/platform_fiber.S
  src/runtime/process.cpp
  src/runtime/sha256.cpp
  src/runtime/watchdog.cpp
  src/runtime/guest_alloc.cpp
  src/runtime/lazy_mem.cpp
  src/runtime/hle/hle.cpp
  src/runtime/hle/kernel32.cpp
  src/runtime/hle/locale.cpp
  src/runtime/hle/winmm_timer.cpp
  src/runtime/hle/kernel32_file.cpp
  src/runtime/hle/kernel32_sync.cpp
  src/runtime/hle/kernel32_seh.cpp
  src/runtime/hle/kernel32_fiber.cpp
  src/runtime/hle/kernel32_profile.cpp
  src/runtime/hle/profile.cpp
  src/runtime/hle/seh64.cpp
  src/runtime/hle/kernel32_misc.cpp
  src/runtime/hle/advapi32.cpp
  src/runtime/hle/user32_input.cpp
  src/runtime/hle/user32_window.cpp
  src/runtime/hle/display_modes.cpp
  src/runtime/hle/gdi32.cpp
  src/runtime/hle/shell_net.cpp
  src/runtime/hle/ws2_32.cpp
  src/runtime/hle/com.cpp
  src/runtime/hle/present.cpp)
target_link_libraries(recomp_runtime PUBLIC recomp_image recomp_x87
                      SDL3::SDL3 Threads::Threads
                      PRIVATE recomp_gfx)  # presentation (hle/present.cpp)
# Nothing in a game refers to an HLE module's symbols: keep the linker
# from dropping them where it links --as-needed (ld64 keeps every dylib).
if(NOT APPLE)
  target_link_options(recomp_runtime INTERFACE "LINKER:--no-as-needed")
endif()

if(FFMPEG_FOUND)
  # The software mixer, its sources, the EAX model and the reverb; no HLE
  # in it (it logs through the runtime's WarnF).
  add_library(recomp_audio SHARED
    src/runtime/audio/source.cpp
    src/runtime/audio/mixer.cpp
    src/runtime/audio/reverb.cpp
    src/runtime/audio/digital_reverb.cpp
    src/runtime/audio/miles65.cpp
    src/runtime/audio/eax.cpp)
  # The 5.1 mix through the host's spatial renderer (spatial_output.h):
  # macOS's spatial mixer; elsewhere none, and the mix stays stereo.
  if(APPLE AND NOT RECOMP_IOS)
    target_sources(recomp_audio PRIVATE src/runtime/audio/spatial_output_mac.cpp
                   src/runtime/audio/spatial_chain_mac.cpp)
    target_link_libraries(recomp_audio PRIVATE "-framework AudioToolbox" "-framework CoreAudio"
                          "-framework CoreFoundation")
  else()
    target_sources(recomp_audio PRIVATE src/runtime/audio/spatial_output_none.cpp)
  endif()
  target_include_directories(recomp_audio PUBLIC src)
  target_compile_features(recomp_audio PUBLIC cxx_std_20)
  target_link_libraries(recomp_audio PUBLIC SDL3::SDL3 PkgConfig::FFMPEG
                        PRIVATE recomp_runtime)
  # Per-sample host paths: optimised in every build type.
  set_source_files_properties(src/runtime/audio/mixer.cpp
    src/runtime/audio/source.cpp TARGET_DIRECTORY recomp_audio
    PROPERTIES COMPILE_OPTIONS "-O2")
  # The digital reverb and Miles 6.5's levels round like the original
  # only without contraction into FMA.
  set_source_files_properties(src/runtime/audio/digital_reverb.cpp
    src/runtime/audio/miles65.cpp TARGET_DIRECTORY recomp_audio
    PROPERTIES COMPILE_OPTIONS "-O2;-ffp-contract=off")

  # Miles Sound System (mss32) on the software mixer.
  add_library(recomp_mss32 SHARED src/runtime/hle/mss32.cpp)
  target_link_libraries(recomp_mss32 PUBLIC recomp_runtime recomp_audio)

  # DirectSound 8 (dsound) on the same software mixer.
  add_library(recomp_dsound SHARED src/runtime/hle/dsound.cpp)
  target_link_libraries(recomp_dsound PUBLIC recomp_runtime recomp_audio)

  # Bink video (binkw32) on ffmpeg; audio through the Miles mixer.
  add_library(recomp_bink SHARED src/runtime/hle/binkw32.cpp
              src/runtime/hle/bink_play.cpp
              src/runtime/hle/bink_source.cpp)
  target_link_libraries(recomp_bink PUBLIC recomp_mss32)

  # The Windows Media Format SDK's synchronous reader (wmvcore) on ffmpeg:
  # audio files decoded to PCM.
  add_library(recomp_wmvcore SHARED src/runtime/hle/wmvcore.cpp)
  target_link_libraries(recomp_wmvcore PUBLIC recomp_runtime PRIVATE PkgConfig::FFMPEG)
endif()

# HLSL (D3DX 9's dialect) to GLSL (runtime/hlsl/hlsl.h); no HLE in it,
# also used by the recomp_hlslc dev tool.
add_library(recomp_hlsl SHARED
  src/runtime/hlsl/preprocess.cpp
  src/runtime/hlsl/parse.cpp
  src/runtime/hlsl/check.cpp
  src/runtime/hlsl/glsl.cpp
  src/runtime/hlsl/hlsl.cpp
  src/runtime/hlsl/bytecode.cpp
  src/runtime/hlsl/capture_position.cpp)
target_include_directories(recomp_hlsl PUBLIC src)
target_compile_features(recomp_hlsl PUBLIC cxx_std_20)
if(NOT RECOMP_IOS)
  add_subdirectory(tools/hlslc)
endif()

# gfx::Device and its backends; no HLE in it, shared by the graphics API
# modules below. Backends:
# - SDL_GPU (gfx/gpu_device.cpp): always; Vulkan, or Metal on macOS;
# - d3d9 through dxvk-native (gfx/d3d9_device.cpp): when DXVK_NATIVE_DIR
#   is set (Linux), with RECOMP_HAVE_D3D9 defined for the runtime too.
add_library(recomp_gfx SHARED
  src/runtime/gfx/format.cpp
  src/runtime/gfx/device.cpp
  src/runtime/gfx/gpu_device.cpp
  src/runtime/gfx/shader_compile.cpp
  src/runtime/gfx/target_size.cpp
  src/runtime/gfx/frame_log.cpp
  src/runtime/achievements.cpp)
target_include_directories(recomp_gfx PUBLIC src)
target_compile_features(recomp_gfx PUBLIC cxx_std_20)
# Shaders translated at run time (Direct3D 9) are compiled then: glslang
# to SPIR-V, and SPIRV-Cross to MSL on macOS (gfx/shader_compile.cpp).
find_package(glslang CONFIG REQUIRED)
target_link_libraries(recomp_gfx PUBLIC SDL3::SDL3 recomp_hlsl
  PRIVATE recomp_image glslang::glslang glslang::SPIRV glslang::glslang-default-resource-limits)
if(APPLE)
  # SPIRV-Cross's per-module configs do not find their dependencies.
  find_package(spirv_cross_core CONFIG REQUIRED)
  find_package(spirv_cross_glsl CONFIG REQUIRED)
  find_package(spirv_cross_msl CONFIG REQUIRED)
  target_link_libraries(recomp_gfx PRIVATE spirv-cross-msl)
  # The Metal backend (Objective-C++, ARC), its pipeline archive
  # (gfx/metal_archive.h), its ray-traced scene, shadows and reflections
  # (gfx/rt_scene.h, gfx/rt_alpha.h, gfx/rt_shadow.h, gfx/rt_reflection.h,
  # gfx/rt_forward_reflection.h), the accumulation of sparsely traced terms
  # (gfx/rt_accumulate.h) and MetalFX's denoiser of the lit scene
  # (gfx/rt_denoise.h). prewarm.mm: PrewarmCaches (gfx/prewarm.h), for
  # launchers.
  target_sources(recomp_gfx PRIVATE src/runtime/gfx/metal_device.mm src/runtime/gfx/metal_archive.mm
                 src/runtime/gfx/prewarm.mm src/runtime/gfx/rt_scene.mm
                 src/runtime/gfx/rt_alpha.mm src/runtime/gfx/rt_shadow.mm src/runtime/gfx/rt_reflection.mm
                 src/runtime/gfx/rt_forward_reflection.mm src/runtime/gfx/rt_denoise.mm
                 src/runtime/gfx/rt_accumulate.mm src/runtime/gfx/rt_many_lights.mm src/runtime/gfx/rt_occlusion.mm src/runtime/gfx/rt_fog.mm
                 src/runtime/gfx/flight_recorder.mm)
  set_source_files_properties(src/runtime/gfx/metal_device.mm src/runtime/gfx/metal_archive.mm
    src/runtime/gfx/prewarm.mm src/runtime/gfx/rt_scene.mm
    src/runtime/gfx/rt_alpha.mm src/runtime/gfx/rt_shadow.mm src/runtime/gfx/rt_reflection.mm
    src/runtime/gfx/rt_forward_reflection.mm src/runtime/gfx/rt_denoise.mm src/runtime/gfx/rt_accumulate.mm
    src/runtime/gfx/rt_many_lights.mm src/runtime/gfx/rt_occlusion.mm src/runtime/gfx/rt_fog.mm
    src/runtime/gfx/flight_recorder.mm
    TARGET_DIRECTORY recomp_gfx PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
  target_link_libraries(recomp_gfx PRIVATE "-framework Metal" "-framework MetalFX"
                        "-framework QuartzCore" "-framework Foundation" "-framework AVFoundation"
                        "-framework CoreMedia" "-framework CoreVideo"
                        "-framework CoreGraphics" "-framework ImageIO")
  if(RECOMP_IOS)
    target_link_libraries(recomp_gfx PRIVATE "-framework UIKit")
  else()
    target_link_libraries(recomp_gfx PRIVATE "-framework AppKit")
    add_subdirectory(tools/shader_check)
  endif()
endif()
# SDL_GPU's shaders, one GLSL source per stage (gfx/shaders): glslang
# compiles it to SPIR-V for Vulkan; for Metal, SPIRV-Cross turns a build
# with Metal's binding order (METAL defined) into MSL source. Either way
# the result is embedded in a header (ff_<stage>.h, array kFf<Stage>).
# Host tools (also when cross-compiling for iOS).
find_program(RECOMP_GLSLANG glslangValidator REQUIRED HINTS /opt/homebrew/bin NO_CMAKE_FIND_ROOT_PATH)
if(APPLE)
  find_program(RECOMP_SPIRV_CROSS spirv-cross REQUIRED HINTS /opt/homebrew/bin NO_CMAKE_FIND_ROOT_PATH)
endif()
set(_shader_dir "${CMAKE_CURRENT_BINARY_DIR}/gfx_shaders")
set(_shader_name_vert kFfVert)
set(_shader_name_frag kFfFrag)
foreach(_stage vert frag)
  set(_src "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/gfx/shaders/ff.${_stage}")
  set(_out "${_shader_dir}/ff_${_stage}.h")
  if(APPLE)
    add_custom_command(
      OUTPUT "${_out}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${_shader_dir}"
      COMMAND "${RECOMP_GLSLANG}" -V --quiet -DMETAL
              -o "${_shader_dir}/ff_${_stage}.spv" "${_src}"
      COMMAND "${RECOMP_SPIRV_CROSS}" --msl --msl-version 20100
              --msl-decoration-binding --msl-no-clip-distance-user-varying
              "${_shader_dir}/ff_${_stage}.spv" --output "${_shader_dir}/ff_${_stage}.metal"
      COMMAND "${CMAKE_COMMAND}" -DIN=${_shader_dir}/ff_${_stage}.metal -DOUT=${_out}
              -DNAME=${_shader_name_${_stage}}
              -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_text.cmake"
      DEPENDS "${_src}" "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_text.cmake" VERBATIM)
  else()
    add_custom_command(
      OUTPUT "${_out}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${_shader_dir}"
      COMMAND "${RECOMP_GLSLANG}" -V --target-env vulkan1.0 --quiet
              --vn ${_shader_name_${_stage}} -o "${_out}" "${_src}"
      DEPENDS "${_src}" VERBATIM)
  endif()
  target_sources(recomp_gfx PRIVATE "${_out}")
endforeach()
# SMAA.hlsl, compiled at run time per pass (gpu_device.cpp): embedded as
# text (kSmaaHlsl).
add_custom_command(
  OUTPUT "${_shader_dir}/smaa_hlsl.h"
  COMMAND "${CMAKE_COMMAND}" -E make_directory "${_shader_dir}"
  COMMAND "${CMAKE_COMMAND}" -DIN=${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/gfx/smaa/SMAA.hlsl
          -DOUT=${_shader_dir}/smaa_hlsl.h -DNAME=kSmaaHlsl
          -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_text.cmake"
  DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/runtime/gfx/smaa/SMAA.hlsl"
          "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_text.cmake" VERBATIM)
target_sources(recomp_gfx PRIVATE "${_shader_dir}/smaa_hlsl.h")
target_include_directories(recomp_gfx PRIVATE "${_shader_dir}")
# Per-pixel host paths: optimised in every build type.
set_source_files_properties(src/runtime/gfx/format.cpp
  TARGET_DIRECTORY recomp_gfx PROPERTIES COMPILE_OPTIONS "-O2")
if(DXVK_NATIVE_DIR)
  find_library(RECOMP_DXVK_D3D9 dxvk_d3d9
    PATHS "${DXVK_NATIVE_DIR}/lib64" "${DXVK_NATIVE_DIR}/lib" NO_DEFAULT_PATH REQUIRED)
  target_sources(recomp_gfx PRIVATE src/runtime/gfx/d3d9_device.cpp)
  target_link_libraries(recomp_gfx PUBLIC "${RECOMP_DXVK_D3D9}")
  target_compile_definitions(recomp_gfx PUBLIC RECOMP_HAVE_D3D9)
  target_compile_definitions(recomp_runtime PUBLIC RECOMP_HAVE_D3D9)
  # Only the d3d9 backend sees dxvk's Windows/D3D9 headers.
  set_source_files_properties(src/runtime/gfx/d3d9_device.cpp
    TARGET_DIRECTORY recomp_gfx PROPERTIES
    INCLUDE_DIRECTORIES "${DXVK_NATIVE_DIR}/include/dxvk"
    COMPILE_DEFINITIONS "DXVK_WSI_SDL3")
endif()

# DirectDraw 7 / Direct3D 7 over gfx::Device.
add_library(recomp_d3d7 SHARED
  src/runtime/hle/ddraw.cpp
  src/runtime/hle/d3d7.cpp)
target_link_libraries(recomp_d3d7 PUBLIC recomp_runtime recomp_gfx)

# XInput 1.3 on SDL gamepads, and the WMI that tells games which
# DirectInput game controllers are XInput pads.
add_library(recomp_xinput SHARED src/runtime/hle/xinput.cpp src/runtime/hle/wbem.cpp)
target_link_libraries(recomp_xinput PUBLIC recomp_runtime)
if(RECOMP_IOS)
  # A DualSense's triggers through GameController (Objective-C++, ARC).
  target_sources(recomp_xinput PRIVATE src/runtime/hle/pad_effects_ios.mm)
  set_source_files_properties(src/runtime/hle/pad_effects_ios.mm
    TARGET_DIRECTORY recomp_xinput PROPERTIES COMPILE_OPTIONS "-fobjc-arc;-std=c++20")
  target_link_libraries(recomp_xinput PRIVATE "-framework GameController" "-framework Foundation")
endif()

# DirectInput 8 (keyboard and mouse) on the event pump's raw input; it
# lists the XInput pads as game controllers.
add_library(recomp_dinput8 SHARED src/runtime/hle/dinput8.cpp)
target_link_libraries(recomp_dinput8 PUBLIC recomp_runtime recomp_xinput)
if(RECOMP_IOS)
  target_link_libraries(recomp_dinput8 PRIVATE objc)  # the pointer lock's state, for the log
endif()
if(APPLE)
  # iOS: the pointer's style; macOS: the display's notch (user32_window.cpp)
  target_link_libraries(recomp_runtime PRIVATE objc)
endif()

# Direct3D 9 and D3DX 9 over gfx::Device.
add_library(recomp_d3d9 SHARED src/runtime/hle/d3d9.cpp src/runtime/hle/d3d9_draw.cpp
  src/runtime/hle/d3d9_resource.cpp src/runtime/hle/shared_heap.cpp src/runtime/hle/d3dx9.cpp)
target_link_libraries(recomp_d3d9 PUBLIC recomp_runtime recomp_gfx recomp_hlsl)
# D3DX's maths rounds like the original only without contraction into FMA.
set_source_files_properties(src/runtime/hle/d3dx9.cpp TARGET_DIRECTORY recomp_d3d9
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

# Direct3D 8 on the Direct3D 9 HLE.
add_library(recomp_d3d8 SHARED src/runtime/hle/d3d8.cpp)
target_link_libraries(recomp_d3d8 PUBLIC recomp_d3d9)

# OpenGL 1.x (opengl32, wgl, gdi32 pixel formats) over gfx::Device.
add_library(recomp_opengl SHARED
  src/runtime/gl/context.cpp
  src/runtime/hle/opengl32.cpp)
target_link_libraries(recomp_opengl PUBLIC recomp_runtime recomp_gfx)

# dbghelp (UnDecorateSymbolName) on LLVM's Microsoft demangler.
# The x64 C and C++ runtime DLLs (UCRT, VCRUNTIME140, MSVCP140): x64 guests
# import them, 32-bit ones link their CRT statically.
add_library(recomp_ucrt SHARED src/runtime/hle/ucrt.cpp src/runtime/hle/ucrt_stdio.cpp
            src/runtime/hle/ucrt_time.cpp
            src/runtime/hle/vcruntime.cpp src/runtime/hle/vcruntime_eh.cpp
            src/runtime/hle/msvcp140.cpp)
target_link_libraries(recomp_ucrt PUBLIC recomp_runtime PRIVATE coremath)

# Store and online service SDKs (GOG Galaxy, ...), answering as offline.
add_library(recomp_online SHARED src/runtime/hle/galaxy64.cpp)
target_link_libraries(recomp_online PUBLIC recomp_runtime)

# Games for Windows - LIVE (xlive.dll), answering as an offline local profile.
# Achievement forwarding calls into recomp_gfx, where a port installs its
# handler (runtime/achievements.h). With none installed the calls stay the
# old success-and-discard.
add_library(recomp_xlive SHARED src/runtime/hle/xlive.cpp)
target_link_libraries(recomp_xlive PUBLIC recomp_runtime PRIVATE recomp_gfx)

# SDL2.dll for x64 guests that link it themselves, on the host's SDL3.
add_library(recomp_sdl2 SHARED src/runtime/hle/sdl2.cpp src/runtime/hle/sdl2_video.cpp)
target_link_libraries(recomp_sdl2 PUBLIC recomp_runtime SDL3::SDL3)

add_library(recomp_dbghelp SHARED src/runtime/hle/dbghelp.cpp)
if(RECOMP_IOS)
  # The host's libLLVMDemangle.a is built for macOS: its sources (the same
  # LLVM release, llvm/lib/Demangle) are built here instead.
  set(RECOMP_LLVM_DEMANGLE_SRC "" CACHE PATH "llvm/lib/Demangle sources (iOS builds)")
  file(GLOB _demangle "${RECOMP_LLVM_DEMANGLE_SRC}/*.cpp")
  if(NOT _demangle)
    message(FATAL_ERROR "set RECOMP_LLVM_DEMANGLE_SRC to LLVM's lib/Demangle sources")
  endif()
  add_library(recomp_llvm_demangle STATIC ${_demangle})
  target_include_directories(recomp_llvm_demangle PRIVATE "${RECOMP_LLVM_ROOT}/include")
  target_compile_features(recomp_llvm_demangle PRIVATE cxx_std_17)
  set_target_properties(recomp_llvm_demangle PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_link_libraries(recomp_dbghelp PUBLIC recomp_runtime recomp_llvm_demangle)
else()
  find_library(RECOMP_LLVM_DEMANGLE libLLVMDemangle.a
    PATHS "${RECOMP_LLVM_ROOT}/lib64" "${RECOMP_LLVM_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)
  target_link_libraries(recomp_dbghelp PUBLIC recomp_runtime "${RECOMP_LLVM_DEMANGLE}")
endif()
target_include_directories(recomp_dbghelp PRIVATE "${RECOMP_LLVM_ROOT}/include")

set(RECOMP_PGO "" CACHE STRING "Lifted code PGO: empty, generate, or a .profdata path")
# ThinLTO across the lifted files: a game's thousands of tiny functions
# (accessors, vector maths) are then inlined into callers in other files,
# without the register spill and reload around every call. The game's
# executable must link with -flto=thin too.
option(RECOMP_LTO "ThinLTO of lifted code" OFF)
# A game's opt-in (sse.h, RECOMP_SSE_HOST): SSE arithmetic as the host's,
# without the checks that keep NaN results and MXCSR flags bit-exact.
option(RECOMP_SSE_HOST "Host SSE arithmetic in lifted code" OFF)
# A game's opt-in (lifted.h, RECOMP_TSO): x86's memory order between
# threads on a weakly ordered host (acquire loads, release stores).
option(RECOMP_TSO "x86 memory order in lifted code" OFF)

# The host CPU lifted code is tuned for: on Apple's arm64 the M1 family
# (Mac and iPad M1 and later, A14 and later), whose instructions and
# scheduling model the generic arm64 target leaves unused.
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64)$")
  set(RECOMP_HOST_CPU "apple-m1" CACHE STRING "-mcpu for lifted code (empty: the compiler's default)")
else()
  set(RECOMP_HOST_CPU "" CACHE STRING "-mcpu for lifted code (empty: the compiler's default)")
endif()

# Hot host runtime dylibs: -O3 (and -mcpu / ThinLTO when enabled) in
# Release / RelWithDebInfo builds. Precision-sensitive libraries (recomp_x87,
# softfloat) and per-file -ffp-contract=off sources (digital_reverb, miles65,
# d3dx9) keep their exact flags.
set(_recomp_hot_dylibs recomp_image recomp_runtime recomp_gfx recomp_d3d9 recomp_hlsl)
if(TARGET recomp_audio)
  list(APPEND _recomp_hot_dylibs recomp_audio)
endif()
foreach(_lib IN LISTS _recomp_hot_dylibs)
  target_compile_options(${_lib} PRIVATE
    $<$<CONFIG:Release,RelWithDebInfo>:-O3>
    $<$<AND:$<BOOL:${RECOMP_HOST_CPU}>,$<CONFIG:Release,RelWithDebInfo>>:-mcpu=${RECOMP_HOST_CPU}>)
  if(RECOMP_LTO)
    target_compile_options(${_lib} PRIVATE $<$<CONFIG:Release,RelWithDebInfo>:-flto=thin>)
    target_link_options(${_lib} PRIVATE $<$<CONFIG:Release,RelWithDebInfo>:-flto=thin>)
  endif()
endforeach()

# recomp_add_lifted(<target> <dir>): an OBJECT library of the lifter's
# output in <dir> (globbed, so re-run cmake after lifting), with the
# registration of its function table (runtime/lifted_table.cpp). Defines
# nothing when <dir> has no lifted code yet.
function(recomp_add_lifted target dir)
  file(GLOB _gen CONFIGURE_DEPENDS "${dir}/*.cpp")
  if(NOT _gen)
    return()
  endif()
  # Lifted code is always optimised: at -O0 it would be unusably slow and
  # debug info for 100+ MB of generated source is not useful.
  add_library(${target} OBJECT ${_gen} "${RECOMP_ROOT}/src/runtime/lifted_table.cpp")
  target_include_directories(${target} PRIVATE "${RECOMP_ROOT}/src")
  target_compile_features(${target} PRIVATE cxx_std_20)
  # -fnon-call-exceptions: guest access violations are raised from the
  # SIGSEGV handler and may unwind (GuestResume) out of the faulting frame.
  # No stack protector (as for recomp_x87): every lifted function with an
  # Xmm or x87 local got a canary load and check; the guest stack lives in
  # guest memory, so the host frames it guards hold no guest buffers.
  target_compile_options(${target} PRIVATE -O2 -g0 -fno-strict-aliasing
                         -fnon-call-exceptions -fno-stack-protector
                         ${RECOMP_X87_FP_FLAGS} ${RECOMP_FAULT_FRAME_FLAGS})
  if(RECOMP_HOST_CPU)
    target_compile_options(${target} PRIVATE -mcpu=${RECOMP_HOST_CPU})
  endif()
  if(RECOMP_LTO)
    target_compile_options(${target} PRIVATE -flto=thin)
  endif()
  if(RECOMP_SSE_HOST)
    target_compile_definitions(${target} PRIVATE RECOMP_SSE_HOST)
  endif()
  if(RECOMP_TSO)
    target_compile_definitions(${target} PRIVATE RECOMP_TSO)
  endif()
  # Profile-guided optimisation (RECOMP_PGO): "generate" instruments the
  # lifted code (the executable must link with -fprofile-instr-generate
  # too, and write the counts from GameConfig::before_exit, to
  # LLVM_PROFILE_FILE); a .profdata path optimises with that profile.
  if(RECOMP_PGO STREQUAL "generate")
    target_compile_options(${target} PRIVATE -fprofile-instr-generate)
  elseif(RECOMP_PGO)
    target_compile_options(${target} PRIVATE -fprofile-instr-use=${RECOMP_PGO}
                           -Wno-profile-instr-unprofiled -Wno-profile-instr-out-of-date)
  endif()
endfunction()

# recomp_add_lift_tests(EXE <exe> SYMBOLS <dir> MANIFEST <file> [X64]):
# oracle tests that run every x87, integer and SSE instruction form found
# in the EXE lifted and natively (x86-64 hosts only). X64: the EXE is an
# x64 image; its integer and SSE/AVX forms go to tests/lift_x64_test.cpp
# (lift_int64, lift_sse64; the latter needs an AVX host).
function(recomp_add_lift_tests)
  cmake_parse_arguments(A "X64" "EXE;SYMBOLS;MANIFEST" "" ${ARGN})
  if(NOT EXISTS "${A_EXE}" OR
     NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    return()
  endif()
  set(_tests "${RECOMP_ROOT}/tests")
  if(A_X64)
    foreach(_kind int sse)
      set(_forms "${CMAKE_CURRENT_BINARY_DIR}/lift_${_kind}64_forms.cpp")
      add_custom_command(OUTPUT "${_forms}"
        COMMAND recomp_lift --exe "${A_EXE}" --symbols "${A_SYMBOLS}"
                --manifest "${A_MANIFEST}" --${_kind}-test "${_forms}"
        DEPENDS recomp_lift "${A_MANIFEST}"
        COMMENT "Lifting the EXE's ${_kind} instruction forms for lift_${_kind}64_test")
      add_executable(lift_${_kind}64_test "${_tests}/lift_x64_test.cpp" "${_forms}")
      target_include_directories(lift_${_kind}64_test PRIVATE "${RECOMP_ROOT}/src" "${_tests}")
      target_link_libraries(lift_${_kind}64_test PRIVATE recomp_x87 recomp_image)
      target_compile_options(lift_${_kind}64_test PRIVATE -O1 -fno-strict-aliasing
                             ${RECOMP_X87_FP_FLAGS})
      if(_kind STREQUAL "sse")
        target_compile_definitions(lift_${_kind}64_test PRIVATE LIFT_X64_SSE)
      endif()
      add_test(NAME lift_${_kind}64 COMMAND lift_${_kind}64_test)
      set_tests_properties(lift_${_kind}64 PROPERTIES TIMEOUT 1800)
    endforeach()
    return()
  endif()
  foreach(_kind x87 int sse)
    set(_forms "${CMAKE_CURRENT_BINARY_DIR}/lift_${_kind}_forms.cpp")
    add_custom_command(OUTPUT "${_forms}"
      COMMAND recomp_lift --exe "${A_EXE}" --symbols "${A_SYMBOLS}"
              --manifest "${A_MANIFEST}" --${_kind}-test "${_forms}"
      DEPENDS recomp_lift "${A_MANIFEST}"
      COMMENT "Lifting the EXE's ${_kind} instruction forms for lift_${_kind}_test")
    add_executable(lift_${_kind}_test "${_tests}/lift_${_kind}_test.cpp" "${_forms}")
    target_include_directories(lift_${_kind}_test PRIVATE "${RECOMP_ROOT}/src" "${_tests}")
    target_link_libraries(lift_${_kind}_test PRIVATE recomp_x87 recomp_image)
    target_compile_options(lift_${_kind}_test PRIVATE -O1 -fno-strict-aliasing
                           ${RECOMP_X87_FP_FLAGS})
    add_test(NAME lift_${_kind} COMMAND lift_${_kind}_test)
  endforeach()
  set_tests_properties(lift_x87 PROPERTIES TIMEOUT 600)
  set_tests_properties(lift_int PROPERTIES TIMEOUT 900)
  set_tests_properties(lift_sse PROPERTIES TIMEOUT 900)
endfunction()

# recomp_add_digital_reverb_test(DLL <mss32.dll>): checks the Miles-
# compatible digital reverb against the original routines of the user's
# installed mss32.dll (Miles 6.5e), lifted at build time with --only into
# the build tree and run on the x87 model. Nothing from the DLL is kept in
# the source tree; without the DLL there is no test. The routines' VAs are
# those of one build, so any other DLL is skipped (by its SHA-256).
function(recomp_add_digital_reverb_test)
  cmake_parse_arguments(A "" "DLL" "" ${ARGN})
  if(NOT EXISTS "${A_DLL}")
    return()
  endif()
  # mss32.dll 6.5e (docs/miles.md).
  set(_known 7855b8fbae917cb8449f2d4361ab61b5ecec4df0a11130d797cb0aa99b4260ea)
  file(SHA256 "${A_DLL}" _hash)
  if(NOT _hash STREQUAL _known)
    message(STATUS "digital_reverb_oracle: ${A_DLL} is not the mss32.dll 6.5e build "
                   "its addresses come from (SHA-256 ${_hash}); test skipped")
    return()
  endif()
  set(_dir "${CMAKE_CURRENT_BINARY_DIR}/digital_reverb_oracle")
  foreach(_tsv functions exports jumptables)
    file(WRITE "${_dir}/symbols/${_tsv}.tsv" "header\n")
  endforeach()
  file(WRITE "${_dir}/empty.manifest" "")
  set(_gen "${_dir}/gen/gen_000.cpp" "${_dir}/gen/table.cpp")
  add_custom_command(OUTPUT ${_gen}
    COMMAND recomp_lift --exe "${A_DLL}" --symbols "${_dir}/symbols"
            --manifest "${_dir}/empty.manifest"
            --only 2112AA10,2112AA70,2112ACE0,2112B040,2112B0F0,2112BCC0
            --out "${_dir}/gen"
    DEPENDS recomp_lift "${A_DLL}"
    COMMENT "Lifting mss32's reverb routines for digital_reverb_oracle_test")
  add_executable(digital_reverb_oracle_test "${RECOMP_ROOT}/tests/digital_reverb_test.cpp"
                 "${RECOMP_ROOT}/src/runtime/audio/digital_reverb.cpp" ${_gen})
  target_compile_definitions(digital_reverb_oracle_test PRIVATE DIGITAL_REVERB_ORACLE)
  target_include_directories(digital_reverb_oracle_test PRIVATE "${RECOMP_ROOT}/src")
  target_link_libraries(digital_reverb_oracle_test PRIVATE recomp_x87 recomp_image)
  target_compile_options(digital_reverb_oracle_test PRIVATE -O2 -ffp-contract=off
                         -fno-strict-aliasing)
  add_test(NAME digital_reverb_oracle COMMAND digital_reverb_oracle_test "${A_DLL}")
  set_tests_properties(digital_reverb_oracle PROPERTIES TIMEOUT 600)
endfunction()

# recomp_add_fast2d_test(MSS32 <mss32.dll> FAST2D <msssoft.m3d>): checks
# Miles 6.5's sample levels and Fast 2D (runtime/audio/miles65) bit for bit
# against the original routines, lifted from the user's installed Miles
# 6.5e at build time (tests/fast2d_test.cpp). Nothing from the DLLs is
# stored in the source tree; skipped unless both files are given and are
# the builds the addresses come from.
function(recomp_add_fast2d_test)
  cmake_parse_arguments(A "" "MSS32;FAST2D" "" ${ARGN})
  if(NOT EXISTS "${A_MSS32}" OR NOT EXISTS "${A_FAST2D}")
    return()
  endif()
  # mss32.dll 6.5e and miles/msssoft.m3d (docs/miles.md).
  set(_known_mss32 7855b8fbae917cb8449f2d4361ab61b5ecec4df0a11130d797cb0aa99b4260ea)
  set(_known_fast2d 62233bebccb6aeb97370a8499c577e2982f46924e3a1bc55c53fa1f8a2404252)
  foreach(_f MSS32 FAST2D)
    file(SHA256 "${A_${_f}}" _hash)
    string(TOLOWER "${_f}" _name)
    if(NOT _hash STREQUAL _known_${_name})
      message(STATUS "fast2d_oracle: ${A_${_f}} is not the Miles 6.5e build "
                     "its addresses come from (SHA-256 ${_hash}); test skipped")
      return()
    endif()
  endforeach()
  set(_dir "${CMAKE_CURRENT_BINARY_DIR}/fast2d_oracle")
  foreach(_tsv functions exports jumptables)
    file(WRITE "${_dir}/symbols/${_tsv}.tsv" "header\n")
  endforeach()
  file(WRITE "${_dir}/empty.manifest" "")
  set(_gen "${_dir}/gen/gen_000.cpp" "${_dir}/gen/gen_msssoft_000.cpp" "${_dir}/gen/table.cpp")
  add_custom_command(OUTPUT ${_gen}
    COMMAND recomp_lift --exe "${A_MSS32}" --symbols "${_dir}/symbols"
            --manifest "${_dir}/empty.manifest"
            --module "${A_FAST2D}" --symbols "${_dir}/symbols"
            --manifest "${_dir}/empty.manifest"
            --only 2112A810,2112A930,21136D30,22401000,22401870,224019B0
            --out "${_dir}/gen"
    DEPENDS recomp_lift "${A_MSS32}" "${A_FAST2D}"
    COMMENT "Lifting Miles 6.5e's level and Fast 2D routines for fast2d_oracle_test")
  add_executable(fast2d_oracle_test "${RECOMP_ROOT}/tests/fast2d_test.cpp"
                 "${RECOMP_ROOT}/src/runtime/audio/miles65.cpp" ${_gen})
  target_compile_definitions(fast2d_oracle_test PRIVATE FAST2D_ORACLE)
  target_include_directories(fast2d_oracle_test PRIVATE "${RECOMP_ROOT}/src")
  target_compile_features(fast2d_oracle_test PRIVATE cxx_std_20)
  target_link_libraries(fast2d_oracle_test PRIVATE recomp_x87 recomp_image)
  target_compile_options(fast2d_oracle_test PRIVATE -O2 -ffp-contract=off
                         -fno-strict-aliasing)
  add_test(NAME fast2d_oracle COMMAND fast2d_oracle_test "${A_MSS32}" "${A_FAST2D}")
  set_tests_properties(fast2d_oracle PROPERTIES TIMEOUT 600)
endfunction()

if(PROJECT_IS_TOP_LEVEL)
  enable_testing()
endif()
if(NOT RECOMP_IOS)
  add_subdirectory(tests)
endif()
# Dev tool: renders the EAX capture cases with recomp_audio (eax_render).
if(PROJECT_IS_TOP_LEVEL AND FFMPEG_FOUND AND NOT RECOMP_IOS)
  add_subdirectory(tools/eax_capture)
endif()
