# muse_legacy: Muse-Glimmer-30B text generation on the GPU (HIP, gfx1151).
# No CPU provider exists in this extension; CPU code is test-only.

# ---- P1: scaffold ----------------------------------------------------------
gufo_extension_target(
  NAME gufo_muse_legacy
  SOURCES src/muse_glimmer/provider.cpp
  LINK_LIBRARIES gufo_ext_runtime
)

gufo_extension_target(
  NAME gufo_muse_legacy_hip
  SOURCES
    src/muse_glimmer/provider.cpp
    src/muse_glimmer/config.cpp
    src/muse_glimmer/safetensors.cpp
    src/muse_glimmer/model_files.cpp
    # P4/P5 sources are added in their own blocks below.
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host roc::hipblas roc::hipblaslt
)
# Check the imported ROCm targets on non-Nix SDK installations as well.
if(TARGET gufo_muse_legacy_hip)
  foreach(_muse_glimmer_rocm IN ITEMS hip::host roc::hipblas roc::hipblaslt)
    if(NOT TARGET ${_muse_glimmer_rocm})
      message(FATAL_ERROR "muse_legacy: gufo_muse_legacy_hip links ${_muse_glimmer_rocm}, "
        "which this Gufo SDK did not provide. Install ROCm HIP, hipBLAS and "
        "hipBLASLt and use a Gufo SDK whose HIP build found them.")
    endif()
  endforeach()
  target_compile_definitions(gufo_muse_legacy_hip PRIVATE MUSE_GLIMMER_PROVIDER_RUNTIME=1)
  target_include_directories(gufo_muse_legacy_hip PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  set_target_properties(gufo_muse_legacy_hip PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES)
endif()

gufo_extension_target(
  NAME muse_glimmer_config_test
  SOURCES tests/config_test.cpp src/muse_glimmer/config.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_config_test)
  target_include_directories(muse_glimmer_config_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME muse_glimmer.config COMMAND muse_glimmer_config_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/config.json"
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/generation_config.json")
  set_tests_properties(muse_glimmer.config PROPERTIES LABELS "muse_glimmer;cpu;metadata")
endif()

gufo_extension_target(
  NAME muse_glimmer_weight_map_test
  SOURCES
    tests/weight_map_test.cpp
    src/muse_glimmer/config.cpp
    src/muse_glimmer/safetensors.cpp
    src/muse_glimmer/model_files.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_weight_map_test)
  target_include_directories(muse_glimmer_weight_map_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME muse_glimmer.weight_map COMMAND muse_glimmer_weight_map_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")
  set_tests_properties(muse_glimmer.weight_map PROPERTIES
    LABELS "muse_glimmer;cpu;metadata")
  # The same binary checks the real shard headers when the model directory is
  # given (tests read GUFO_MUSE_GLIMMER_MODEL); without it, exit 77 = skipped.
  add_test(NAME muse_glimmer.weight_map_real COMMAND muse_glimmer_weight_map_test --real)
  set_tests_properties(muse_glimmer.weight_map_real PROPERTIES
    LABELS "muse_glimmer;cpu;metadata;real" SKIP_RETURN_CODE 77)
endif()
# ---- end P1 ----------------------------------------------------------------

# ---- P2: reference tooling and tokenizer -----------------------------------
# The tokenizer bridge (HF tokenizers + MiniJinja, Rust, locked crates, built
# offline by cargo --frozen) is a static library, muse_glimmer_hf_tokenizer.
# The provider links it with src/muse_glimmer/tokenizer.cpp (integration, P8).
gufo_extension_target(
  NAME muse_glimmer_tokenizer_test
  SOURCES tests/tokenizer_test.cpp src/muse_glimmer/tokenizer.cpp src/muse_glimmer/gguf/components.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_tokenizer_test OR TARGET gufo_muse_legacy_hip)
  add_subdirectory("${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/tokenizer-rs"
                   "${CMAKE_CURRENT_BINARY_DIR}/tokenizer-rs")
endif()
if(TARGET gufo_muse_legacy_hip)
  target_sources(gufo_muse_legacy_hip PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/tokenizer.cpp")
  target_link_libraries(gufo_muse_legacy_hip PRIVATE muse_glimmer_hf_tokenizer)
endif()
if(TARGET muse_glimmer_tokenizer_test)
  target_include_directories(muse_glimmer_tokenizer_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  target_link_libraries(muse_glimmer_tokenizer_test PRIVATE muse_glimmer_hf_tokenizer)
  # Both tests read the model's small tokenizer files from
  # GUFO_MUSE_GLIMMER_TOKENIZER or GUFO_MUSE_GLIMMER_MODEL; unset is exit 77.
  add_test(NAME muse_glimmer.tokenizer COMMAND muse_glimmer_tokenizer_test tokenizer
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tokenizer_goldens.json")
  set_tests_properties(muse_glimmer.tokenizer PROPERTIES
    LABELS "muse_glimmer;cpu;tokenizer" SKIP_RETURN_CODE 77)
  add_test(NAME muse_glimmer.chat_template COMMAND muse_glimmer_tokenizer_test chat
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/chat_goldens.json")
  set_tests_properties(muse_glimmer.chat_template PROPERTIES
    LABELS "muse_glimmer;cpu;tokenizer" SKIP_RETURN_CODE 77)
endif()
# ---- end P2 ----------------------------------------------------------------

# ---- P3: CPU reference graph (test-only targets added by P3) ---------------
# TEST-ONLY: reference.cpp is never a source of any provider target.
gufo_extension_target(
  NAME muse_glimmer_reference_tiny_test
  SOURCES
    tests/reference_tiny_test.cpp
    src/muse_glimmer/reference.cpp
    src/muse_glimmer/config.cpp
    src/muse_glimmer/safetensors.cpp
    src/muse_glimmer/model_files.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_reference_tiny_test)
  target_include_directories(muse_glimmer_reference_tiny_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME muse_glimmer.reference_tiny COMMAND muse_glimmer_reference_tiny_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny")
  set_tests_properties(muse_glimmer.reference_tiny PROPERTIES LABELS "muse_glimmer;cpu;reference")
endif()
# ---- end P3 ----------------------------------------------------------------

# ---- Q3 cpuref: FP32 CPU reference of the GGUF graph (muse-q4) -------------
# TEST-ONLY: reference.cpp and reference_gguf.cpp are never sources of a
# provider target. The one CPU dequantizer of the tree is the vendored Gufo
# v0.41.0 ggml_dequant.cpp (MIT); it is compiled without fused multiply-add so
# its results equal gguf-py's bit for bit (set_source_files_properties below,
# directory-wide).
gufo_extension_target(
  NAME muse_glimmer_gguf_reference_tiny_test
  SOURCES
    tests/gguf_reference_tiny_test.cpp
    src/muse_glimmer/reference.cpp
    src/muse_glimmer/reference_gguf.cpp
    third_party/gufo-qwen-kernels/ggml_dequant.cpp
    src/muse_glimmer/config.cpp
    src/muse_glimmer/safetensors.cpp
    src/muse_glimmer/model_files.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_gguf_reference_tiny_test)
  target_include_directories(muse_glimmer_gguf_reference_tiny_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  target_include_directories(muse_glimmer_gguf_reference_tiny_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}")
  set_source_files_properties("${GUFO_EXTENSION_BUILD_ROOT}/third_party/gufo-qwen-kernels/ggml_dequant.cpp"
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  add_test(NAME muse_glimmer.gguf_reference_tiny COMMAND muse_glimmer_gguf_reference_tiny_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny")
  set_tests_properties(muse_glimmer.gguf_reference_tiny PROPERTIES LABELS "muse_glimmer;cpu;reference")
endif()
# ---- end Q3 cpuref ---------------------------------------------------------

# ---- P4: HIP text engine (sources, probe and GPU tests added by P4) --------
# The device code is compiled with FP contraction off (no fused multiply-add
# the CPU torch graph does not have) and correctly rounded FP32 division and
# square root, so the norms and the elementwise BF16 steps round as the
# reference does (docs/HARDWARE.md, "Numerics").
if(TARGET gufo_muse_legacy_hip)
  target_sources(gufo_muse_legacy_hip PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/hip/upload_plan.cpp")
  gufo_extension_hip_sources(gufo_muse_legacy_hip
    SOURCES
      src/muse_glimmer/hip/native_ops.hip
      src/muse_glimmer/hip/device_model.hip
      src/muse_glimmer/hip/engine_hip.hip
    OPTIONS -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt)
  # The runner's engine factory (P5) calls CreateHipEngine (hip/hip_engine.hpp)
  # when this is defined.
  target_compile_definitions(gufo_muse_legacy_hip PRIVATE MUSE_GLIMMER_HAVE_HIP_ENGINE=1)
endif()

# CPU: upload plan, memory table, key ranges, chunking, cache arithmetic and
# the BF16 rounding points against CPU torch tables. No HIP header, no device.
gufo_extension_target(
  NAME muse_glimmer_engine_cpu_test
  SOURCES
    tests/engine_cpu_test.cpp
    src/muse_glimmer/hip/upload_plan.cpp
    src/muse_glimmer/config.cpp
    src/muse_glimmer/safetensors.cpp
    src/muse_glimmer/model_files.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_engine_cpu_test)
  target_include_directories(muse_glimmer_engine_cpu_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  add_test(NAME muse_glimmer.engine_plan COMMAND muse_glimmer_engine_cpu_test
    plan "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")
  set_tests_properties(muse_glimmer.engine_plan PROPERTIES
    LABELS "muse_glimmer;cpu;engine-plan")
  add_test(NAME muse_glimmer.engine_numerics COMMAND muse_glimmer_engine_cpu_test
    numerics "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")
  set_tests_properties(muse_glimmer.engine_numerics PROPERTIES
    LABELS "muse_glimmer;cpu;numerics")
endif()

# GPU (gfx1151): written and compiled; run only by the GPU lane.
gufo_extension_target(
  NAME muse_glimmer_gpu_tiny_test
  SOURCES tests/gpu_tiny_test.cpp
  LINK_LIBRARIES gufo_muse_legacy_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host
)
if(TARGET muse_glimmer_gpu_tiny_test)
  target_include_directories(muse_glimmer_gpu_tiny_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  add_test(NAME muse_glimmer.gpu.tiny COMMAND muse_glimmer_gpu_tiny_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")
  set_tests_properties(muse_glimmer.gpu.tiny PROPERTIES
    LABELS "muse_glimmer;gpu;engine;gfx1151" RESOURCE_LOCK muse_glimmer_gpu
    SKIP_RETURN_CODE 77)
endif()

gufo_extension_target(
  NAME muse_glimmer_gpu_parity_test
  SOURCES tests/gpu_parity_test.cpp
  LINK_LIBRARIES gufo_muse_legacy_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host
)
if(TARGET muse_glimmer_gpu_parity_test)
  target_include_directories(muse_glimmer_gpu_parity_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  # Reads GUFO_MUSE_GLIMMER_MODEL and GUFO_MUSE_GLIMMER_REFERENCE; exit 77
  # (skipped) when either is unset.
  add_test(NAME muse_glimmer.gpu.parity COMMAND muse_glimmer_gpu_parity_test)
  set_tests_properties(muse_glimmer.gpu.parity PROPERTIES
    LABELS "muse_glimmer;gpu;parity;real;gfx1151" RESOURCE_LOCK muse_glimmer_gpu
    SKIP_RETURN_CODE 77)
endif()

gufo_extension_target(
  NAME muse_glimmer_probe
  SOURCES tools/muse_glimmer_probe.cpp
  LINK_LIBRARIES gufo_muse_legacy_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host
)
if(TARGET muse_glimmer_probe)
  target_include_directories(muse_glimmer_probe PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
endif()
# ---- end P4 ----------------------------------------------------------------

# ---- P5: provider, runner and session (added by P5) ------------------------
# The shipped target gains the runner, session, generation, the engine factory
# (fails clearly without the HIP engine; there is no CPU engine), the image
# hook seam. image_hook_none.cpp is the text-only image hook; P6's block swaps
# it for the vision hook when MUSE_GLIMMER_IMAGE_INPUT is ON. The tokenizer is
# linked in P2's block and MUSE_GLIMMER_HAVE_HIP_ENGINE is defined in P4's.
if(TARGET gufo_muse_legacy_hip)
  target_sources(gufo_muse_legacy_hip PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/runner.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/tool_dialect.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/session.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/generation.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/engine_factory.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/image_hook_none.cpp"
  )
endif()

gufo_extension_target(
  NAME muse_glimmer_session_test
  SOURCES
    tests/session_test.cpp
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/tool_dialect.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/session.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/generation.cpp"
    src/muse_glimmer/config.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_session_test)
  target_include_directories(muse_glimmer_session_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME muse_glimmer.session COMMAND muse_glimmer_session_test)
  set_tests_properties(muse_glimmer.session PROPERTIES LABELS "muse_glimmer;cpu;session")
endif()
# ---- end P5 ----------------------------------------------------------------

# ---- P6: vision (added by P6) ----------------------------------------------
# Image input for the HIP provider: CPU preprocessing (vision/image.cpp), the
# BF16 vision tower on the device (vision/vision.hip) and the session hook
# (vision/session_hook.cpp, P5's ImageHook seam). Switch it off with
# -DMUSE_GLIMMER_IMAGE_INPUT=OFF (or by changing the default below for an SDK
# install): the provider then links none of these sources, reports
# supports_vision = false and refuses image parts; text is unchanged
# (docs/RECIPES.md, "Text-only build"). The vision tests below are built either
# way: every target extension.json declares must be defined.
option(MUSE_GLIMMER_IMAGE_INPUT "Muse-Glimmer image input (vision tower on the GPU)" ON)
set(_muse_glimmer_root "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer")
set(_muse_glimmer_vision_cpu
  "${_muse_glimmer_root}/vision/geometry.cpp"
  "${_muse_glimmer_root}/vision/plan.cpp"
  "${_muse_glimmer_root}/vision/image.cpp"
  "${_muse_glimmer_root}/vision/image_prompt.cpp"
  "${_muse_glimmer_root}/vision/weights.cpp")
set(_muse_glimmer_vision_device
  "${_muse_glimmer_root}/vision/vision_ops.hip"
  "${_muse_glimmer_root}/vision/vision.hip")
set(_muse_glimmer_model_cpu
  "${_muse_glimmer_root}/config.cpp"
  "${_muse_glimmer_root}/safetensors.cpp"
  "${_muse_glimmer_root}/model_files.cpp")

if(TARGET gufo_muse_legacy_hip AND MUSE_GLIMMER_IMAGE_INPUT)
  target_sources(gufo_muse_legacy_hip PRIVATE
    ${_muse_glimmer_vision_cpu} ${_muse_glimmer_vision_device})
  target_compile_definitions(gufo_muse_legacy_hip PRIVATE MUSE_GLIMMER_IMAGE_INPUT=1)
  # With P5's seam present (after integration) the vision hook replaces P5's
  # link stand-in image_hook_none.cpp; before it, nothing calls the hook.
  if(EXISTS "${_muse_glimmer_root}/image_hook.hpp")
    get_target_property(_muse_glimmer_hip_sources gufo_muse_legacy_hip SOURCES)
    list(REMOVE_ITEM _muse_glimmer_hip_sources "${_muse_glimmer_root}/image_hook_none.cpp")
    set_property(TARGET gufo_muse_legacy_hip PROPERTY SOURCES ${_muse_glimmer_hip_sources})
    target_sources(gufo_muse_legacy_hip PRIVATE "${_muse_glimmer_root}/vision/session_hook.cpp")
  endif()
endif()

gufo_extension_target(
  NAME muse_glimmer_image_test
  SOURCES
    tests/vision/image_test.cpp
    ${_muse_glimmer_vision_cpu}
    ${_muse_glimmer_model_cpu}
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_image_test)
  target_include_directories(muse_glimmer_image_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME muse_glimmer.image COMMAND muse_glimmer_image_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures")
  set_tests_properties(muse_glimmer.image PROPERTIES LABELS "muse_glimmer;cpu;vision")
endif()

# Test-only FP32 CPU reference of the tower (tests/vision/vision_reference.cpp):
# never part of a shipped target.
gufo_extension_target(
  NAME muse_glimmer_vision_reference_tiny_test
  SOURCES
    tests/vision/vision_reference_tiny_test.cpp
    tests/vision/vision_reference.cpp
    ${_muse_glimmer_vision_cpu}
    ${_muse_glimmer_model_cpu}
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_vision_reference_tiny_test)
  target_include_directories(muse_glimmer_vision_reference_tiny_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME muse_glimmer.vision_reference_tiny COMMAND muse_glimmer_vision_reference_tiny_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny")
  set_tests_properties(muse_glimmer.vision_reference_tiny PROPERTIES
    LABELS "muse_glimmer;cpu;vision")
endif()

# Device tower tests (docs/RECIPES.md, "Vision tests"). V3 needs the text engine,
# which comes from the provider target (engine factory, HIP engine). The option
# is ON after integration; turn it off only to build the tower tests alone.
option(MUSE_GLIMMER_GPU_VISION_ENGINE "Link the text engine into muse_glimmer.gpu.vision_v3" ON)
gufo_extension_target(
  NAME muse_glimmer_gpu_vision_test
  SOURCES
    tests/vision/gpu_vision_test.cpp
    ${_muse_glimmer_vision_cpu}
    ${_muse_glimmer_vision_device}
    ${_muse_glimmer_model_cpu}
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host roc::hipblas
)
if(TARGET muse_glimmer_gpu_vision_test)
  target_include_directories(muse_glimmer_gpu_vision_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  set_target_properties(muse_glimmer_gpu_vision_test PROPERTIES
    HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES)
  if(MUSE_GLIMMER_GPU_VISION_ENGINE AND TARGET gufo_muse_legacy_hip)
    target_compile_definitions(muse_glimmer_gpu_vision_test PRIVATE MUSE_GLIMMER_GPU_VISION_ENGINE=1)
    target_link_libraries(muse_glimmer_gpu_vision_test PRIVATE gufo_muse_legacy_hip)
  endif()
  add_test(NAME muse_glimmer.gpu.vision_tiny COMMAND muse_glimmer_gpu_vision_test tiny
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny")
  add_test(NAME muse_glimmer.gpu.vision COMMAND muse_glimmer_gpu_vision_test v2)
  add_test(NAME muse_glimmer.gpu.vision_v3 COMMAND muse_glimmer_gpu_vision_test v3)
  set_tests_properties(muse_glimmer.gpu.vision_tiny muse_glimmer.gpu.vision
    muse_glimmer.gpu.vision_v3 PROPERTIES
    LABELS "muse_glimmer;gpu;vision;gfx1151" RESOURCE_LOCK muse_glimmer_gpu
    SKIP_RETURN_CODE 77)
endif()
# ---- end P6 ----------------------------------------------------------------

# ---- Q6: image input for the quantized model (added by q4/vision) ----------
# The released BF16 tower fed from mmproj-kquant.gguf: header validation, the
# tensor map, bounded Q4_K/Q6_K -> BF16 dequantization (vision/mmproj_gguf.*,
# vision/kquant_dequant.hpp, over the vendored ggml_dequant.cpp) and the gguf provider's image hook
# (vision/gguf_hook.cpp, built on the tower hook shared with the released
# path). MUSE_GLIMMER_GGUF_IMAGE_INPUT=OFF builds the text-only provider:
# gguf_hook_none.cpp stands in, so call sites do not change. The tests are
# built either way (every target extension.json declares must be defined).
option(MUSE_GLIMMER_GGUF_IMAGE_INPUT
  "Image input for the quantized model (mmproj-kquant.gguf on the vision tower)" ON)
set(_muse_glimmer_mmproj_cpu
  "${_muse_glimmer_root}/vision/mmproj_gguf.cpp"
  "${GUFO_EXTENSION_BUILD_ROOT}/third_party/gufo-qwen-kernels/ggml_dequant.cpp")

if(TARGET gufo_muse_legacy_hip)
  if(MUSE_GLIMMER_GGUF_IMAGE_INPUT)
    target_sources(gufo_muse_legacy_hip PRIVATE
      ${_muse_glimmer_mmproj_cpu}
      "${_muse_glimmer_root}/vision/gguf_hook.cpp")
    target_compile_definitions(gufo_muse_legacy_hip PRIVATE MUSE_GLIMMER_GGUF_IMAGE_INPUT=1)
    if(NOT MUSE_GLIMMER_IMAGE_INPUT)
      # The tower is shared with the released path: add it when that switch
      # is OFF (when ON, the P6 block above already did).
      target_sources(gufo_muse_legacy_hip PRIVATE
        ${_muse_glimmer_vision_cpu} ${_muse_glimmer_vision_device})
    endif()
  else()
    target_sources(gufo_muse_legacy_hip PRIVATE
      "${_muse_glimmer_root}/vision/gguf_hook_none.cpp")
  endif()
endif()

gufo_extension_target(
  NAME muse_glimmer_mmproj_map_test
  SOURCES
    tests/vision/mmproj_map_test.cpp
    ${_muse_glimmer_mmproj_cpu}
    ${_muse_glimmer_vision_cpu}
    ${_muse_glimmer_model_cpu}
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_mmproj_map_test)
  target_include_directories(muse_glimmer_mmproj_map_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  # Offline: a synthetic mmproj written by the test.
  add_test(NAME muse_glimmer.mmproj_map_synthetic COMMAND muse_glimmer_mmproj_map_test synthetic)
  set_tests_properties(muse_glimmer.mmproj_map_synthetic PROPERTIES LABELS "muse_glimmer;cpu;vision")
  # Real files: GUFO_MUSE_GLIMMER_GGUF (directory with mmproj-kquant.gguf) and
  # GUFO_MUSE_GLIMMER_MODEL; exit 77 (skipped) when either is unset.
  add_test(NAME muse_glimmer.mmproj_map COMMAND muse_glimmer_mmproj_map_test real)
  set_tests_properties(muse_glimmer.mmproj_map PROPERTIES
    LABELS "muse_glimmer;cpu;vision;real" SKIP_RETURN_CODE 77)
endif()

# V-Q on the device (tests/vision/gpu_q4_vision_test.cpp). Stage A needs no
# engine; stage B runs the quantized engine, which the test takes from the
# provider target (that target then also supplies the vision sources). With
# an image switch OFF the provider does not hold them, so the test is built
# from its own sources and stops after stage A.
if(MUSE_GLIMMER_IMAGE_INPUT AND MUSE_GLIMMER_GGUF_IMAGE_INPUT)
  gufo_extension_target(
    NAME muse_glimmer_gpu_q4_vision_test
    SOURCES tests/vision/gpu_q4_vision_test.cpp
    LINK_LIBRARIES gufo_muse_legacy_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host roc::hipblas
  )
else()
  gufo_extension_target(
    NAME muse_glimmer_gpu_q4_vision_test
    SOURCES
      tests/vision/gpu_q4_vision_test.cpp
      ${_muse_glimmer_mmproj_cpu}
      ${_muse_glimmer_vision_cpu}
      ${_muse_glimmer_vision_device}
      ${_muse_glimmer_model_cpu}
    LINK_LIBRARIES gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host roc::hipblas
  )
  if(TARGET muse_glimmer_gpu_q4_vision_test)
    target_compile_definitions(muse_glimmer_gpu_q4_vision_test PRIVATE
      MUSE_GLIMMER_Q4_VISION_STAGE_A_ONLY=1)
  endif()
endif()
if(TARGET muse_glimmer_gpu_q4_vision_test)
  target_include_directories(muse_glimmer_gpu_q4_vision_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  set_target_properties(muse_glimmer_gpu_q4_vision_test PROPERTIES
    HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES)
  add_test(NAME muse_glimmer.gpu.q4_vision COMMAND muse_glimmer_gpu_q4_vision_test)
  set_tests_properties(muse_glimmer.gpu.q4_vision PROPERTIES
    LABELS "muse_glimmer;gpu;vision;gfx1151" RESOURCE_LOCK muse_glimmer_gpu
    SKIP_RETURN_CODE 77)
endif()
# ---- end Q6 ----------------------------------------------------------------

# ---- P7: Jacobian lens, branch `lens` only (added by P7) -------------------
# The lens is a second provider of the same extension: muse_glimmer_jlens
# (capability decision, POST /v1/systemone, `gufo decide`). Its target links the
# text provider's target for the engine, the tokenizer and the weight map; the
# lens sources reach those only through __has_include (lens_runtime.cpp), so
# this tree builds without them and an integrated tree uses the real ones.
# TEST-ONLY: lens_reference.cpp and reference.cpp are never sources of a
# provider target.
gufo_extension_target(
  NAME gufo_muse_legacy_jlens_hip
  SOURCES
    src/muse_glimmer/lens/lens_provider.cpp
    src/muse_glimmer/lens/lens_runtime.cpp
    src/muse_glimmer/lens/lens_service.cpp
    src/muse_glimmer/lens/lens_contract.cpp
    src/muse_glimmer/lens/lens_file.cpp
    src/muse_glimmer/lens/pt_reader.cpp
  LINK_LIBRARIES gufo_muse_legacy_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host roc::hipblas
)
if(TARGET gufo_muse_legacy_jlens_hip)
  # Binary16 J widened into an FP32 scratch, one FP32 hipBLAS GEMM per layer
  # (exact products of exact values; FP32 accumulation).
  gufo_extension_hip_sources(gufo_muse_legacy_jlens_hip
    SOURCES src/muse_glimmer/lens/lens_device.hip
    OPTIONS -O2 -ffp-contract=off)
  target_compile_definitions(gufo_muse_legacy_jlens_hip PRIVATE MUSE_GLIMMER_PROVIDER_RUNTIME=1)
  target_include_directories(gufo_muse_legacy_jlens_hip PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  set_target_properties(gufo_muse_legacy_jlens_hip PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES)
  if(TARGET gufo_muse_legacy_hip)
    get_target_property(_muse_lens_defs gufo_muse_legacy_hip COMPILE_DEFINITIONS)
    if(_muse_lens_defs MATCHES "MUSE_GLIMMER_HAVE_HIP_ENGINE")
      target_compile_definitions(gufo_muse_legacy_jlens_hip PRIVATE MUSE_GLIMMER_HAVE_HIP_ENGINE=1)
    endif()
  endif()
endif()

# CPU: the torch-file reader on tiny torch.save files (both J layouts, the
# refusals); with --real, the real lens file's directory and pickle.
gufo_extension_target(
  NAME muse_glimmer_lens_file_test
  SOURCES
    tests/lens_file_test.cpp
    src/muse_glimmer/lens/lens_file.cpp
    src/muse_glimmer/lens/pt_reader.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_lens_file_test)
  target_include_directories(muse_glimmer_lens_file_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME muse_glimmer.lens_file COMMAND muse_glimmer_lens_file_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/lens")
  set_tests_properties(muse_glimmer.lens_file PROPERTIES LABELS "muse_glimmer;cpu;lens")
  # Reads GUFO_MUSE_GLIMMER_LENS; exit 77 (skipped) when it is unset.
  add_test(NAME muse_glimmer.lens_file_real COMMAND muse_glimmer_lens_file_test --real)
  set_tests_properties(muse_glimmer.lens_file_real PROPERTIES
    LABELS "muse_glimmer;cpu;lens;real" SKIP_RETURN_CODE 77)
endif()

# CPU: the request parser and its limits, the response shape, the schemas.
gufo_extension_target(
  NAME muse_glimmer_lens_contract_test
  SOURCES
    tests/lens_contract_test.cpp
    src/muse_glimmer/lens/lens_contract.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_lens_contract_test)
  target_include_directories(muse_glimmer_lens_contract_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME muse_glimmer.lens_contract COMMAND muse_glimmer_lens_contract_test
    "${GUFO_EXTENSION_BUILD_ROOT}/schemas")
  set_tests_properties(muse_glimmer.lens_contract PROPERTIES LABELS "muse_glimmer;cpu;lens")
endif()

# CPU: the lens service on the tiny model through P3's reference engine and the
# scalar J applier against the python read-out. TEST-ONLY sources.
gufo_extension_target(
  NAME muse_glimmer_lens_reference_tiny_test
  SOURCES
    tests/lens_reference_tiny_test.cpp
    src/muse_glimmer/lens/lens_service.cpp
    src/muse_glimmer/lens/lens_contract.cpp
    src/muse_glimmer/lens/lens_file.cpp
    src/muse_glimmer/lens/pt_reader.cpp
    src/muse_glimmer/lens/lens_reference.cpp
    src/muse_glimmer/reference.cpp
    src/muse_glimmer/config.cpp
    src/muse_glimmer/safetensors.cpp
    src/muse_glimmer/model_files.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_lens_reference_tiny_test)
  target_include_directories(muse_glimmer_lens_reference_tiny_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME muse_glimmer.lens_reference_tiny COMMAND muse_glimmer_lens_reference_tiny_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny"
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/lens")
  set_tests_properties(muse_glimmer.lens_reference_tiny PROPERTIES LABELS "muse_glimmer;cpu;lens;reference")
endif()

# GPU (gfx1151): written and compiled; run only by the GPU lane.
gufo_extension_target(
  NAME muse_glimmer_gpu_lens_tiny_test
  SOURCES
    tests/gpu_lens_tiny_test.cpp
    src/muse_glimmer/lens/lens_reference.cpp
    src/muse_glimmer/reference.cpp
  LINK_LIBRARIES gufo_muse_legacy_jlens_hip gufo_muse_legacy_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host roc::hipblas
)
if(TARGET muse_glimmer_gpu_lens_tiny_test)
  target_include_directories(muse_glimmer_gpu_lens_tiny_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  add_test(NAME muse_glimmer.gpu.lens_tiny COMMAND muse_glimmer_gpu_lens_tiny_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny"
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/lens")
  set_tests_properties(muse_glimmer.gpu.lens_tiny PROPERTIES
    LABELS "muse_glimmer;gpu;lens;gfx1151" RESOURCE_LOCK muse_glimmer_gpu
    SKIP_RETURN_CODE 77)
endif()

gufo_extension_target(
  NAME muse_glimmer_gpu_lens_parity_test
  SOURCES
    tests/gpu_lens_parity_test.cpp
    src/muse_glimmer/reference.cpp
  LINK_LIBRARIES gufo_muse_legacy_jlens_hip gufo_muse_legacy_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host roc::hipblas
)
if(TARGET muse_glimmer_gpu_lens_parity_test)
  target_include_directories(muse_glimmer_gpu_lens_parity_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  # Reads GUFO_MUSE_GLIMMER_MODEL, _REFERENCE and _LENS; exit 77 (skipped) when
  # one is unset or the capture has no lens part.
  add_test(NAME muse_glimmer.gpu.lens_parity COMMAND muse_glimmer_gpu_lens_parity_test)
  set_tests_properties(muse_glimmer.gpu.lens_parity PROPERTIES
    LABELS "muse_glimmer;gpu;lens;parity;real;gfx1151" RESOURCE_LOCK muse_glimmer_gpu
    SKIP_RETURN_CODE 77)
endif()
# ---- end P7 ----------------------------------------------------------------

# ---- Q2 (muse-q4-engine): GGUF K-quant engine -------------------------------
# The quantized text engine: the GGUF binding (src/muse_glimmer/gguf/), the
# vendored Gufo K-quant kernels (third_party/gufo-qwen-kernels, MIT, Gufo
# v0.41.0 06aea4c) and the engine (src/muse_glimmer/gguf/hip/). Our own device
# code keeps P4's options (no FP contraction, correctly rounded FP32 division
# and square root). The vendored kernels keep the donor's options per file
# (Gufo src/families/qwen/kernels/CMakeLists.txt): the sixteen-row kernel
# wave64 with iterative-ILP scheduling and line tables only, the GEMV units
# none (wave32, the compiler's default contraction). CreateGgufEngine
# (gguf/gguf_engine.hpp) is defined where MUSE_GLIMMER_HAVE_GGUF_ENGINE is.
set(_muse_glimmer_gguf_cpu
  "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/gguf/gguf_config.cpp"
  "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/gguf/gguf_files.cpp"
  "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/gguf/gguf_plan.cpp")
set(_muse_glimmer_gguf_oracle
  "${GUFO_EXTENSION_BUILD_ROOT}/third_party/gufo-qwen-kernels/ggml_dequant.cpp")
if(TARGET gufo_muse_legacy_hip)
  target_sources(gufo_muse_legacy_hip PRIVATE ${_muse_glimmer_gguf_cpu})
  target_include_directories(gufo_muse_legacy_hip PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}")
  gufo_extension_hip_sources(gufo_muse_legacy_hip
    SOURCES
      src/muse_glimmer/gguf/hip/gguf_ops.hip
      src/muse_glimmer/gguf/hip/w4a8.hip
      src/muse_glimmer/gguf/hip/gguf_device_model.hip
      src/muse_glimmer/gguf/hip/gguf_engine_hip.hip
    OPTIONS -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt)
  gufo_extension_hip_sources(gufo_muse_legacy_hip
    SOURCES third_party/gufo-qwen-kernels/small_batch_quant16_wave64.hip
    OPTIONS -mwavefrontsize64 -fhip-fp32-correctly-rounded-divide-sqrt
            -gline-tables-only -Xarch_device
            -mllvm=-amdgpu-sched-strategy=iterative-ilp)
  gufo_extension_hip_sources(gufo_muse_legacy_hip
    SOURCES
      third_party/gufo-qwen-kernels/gemv_quant.hip
      third_party/gufo-qwen-kernels/gemv.hip)
  target_compile_definitions(gufo_muse_legacy_hip PRIVATE MUSE_GLIMMER_HAVE_GGUF_ENGINE=1)
endif()
# The vendored kernels ship inside the provider: their MIT licence goes with
# the extension's own (THIRD_PARTY_NOTICES.md).
install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/third_party/gufo-qwen-kernels/LICENSE"
  DESTINATION share/licenses/gufo/extensions/muse_glimmer
  RENAME gufo-qwen-kernels-LICENSE)

# CPU: the GGUF binding on in-memory images (every refusal), the engine's
# chunking, key ranges, RoPE tables and memory claim; with --real the real
# file's 731 tensors (GUFO_MUSE_GLIMMER_GGUF, else exit 77).
gufo_extension_target(
  NAME muse_glimmer_gguf_files_test
  SOURCES tests/gguf_files_test.cpp ${_muse_glimmer_gguf_cpu}
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_gguf_files_test)
  target_include_directories(muse_glimmer_gguf_files_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  add_test(NAME muse_glimmer.gguf_files COMMAND muse_glimmer_gguf_files_test)
  set_tests_properties(muse_glimmer.gguf_files PROPERTIES LABELS "muse_glimmer;cpu;gguf")
  add_test(NAME muse_glimmer.gguf_files_real COMMAND muse_glimmer_gguf_files_test --real)
  set_tests_properties(muse_glimmer.gguf_files_real PROPERTIES
    LABELS "muse_glimmer;cpu;gguf;real" SKIP_RETURN_CODE 77)
endif()

# CPU mirror of the kernels: llama.cpp's dequantization (transcribed), the
# vendored test-only oracle and the vendored device decode bit for bit on
# hand-built blocks; host mirrors of the kernels' summation order. With --real
# the same on bytes of every (type, shape) class of the real file. The same
# ggml_dequant.cpp is the tree's one CPU dequantizer: the mmproj loader of the
# provider and all CPU references and tests use it.
gufo_extension_target(
  NAME muse_glimmer_gguf_kquant_cpu_test
  SOURCES tests/gguf_kquant_cpu_test.cpp ${_muse_glimmer_gguf_cpu} ${_muse_glimmer_gguf_oracle}
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_gguf_kquant_cpu_test)
  target_include_directories(muse_glimmer_gguf_kquant_cpu_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  set_source_files_properties(
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/gguf_kquant_cpu_test.cpp"
    ${_muse_glimmer_gguf_oracle}
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  add_test(NAME muse_glimmer.gguf_kquant_cpu COMMAND muse_glimmer_gguf_kquant_cpu_test)
  set_tests_properties(muse_glimmer.gguf_kquant_cpu PROPERTIES LABELS "muse_glimmer;cpu;gguf;kernels")
  add_test(NAME muse_glimmer.gguf_kquant_cpu_real COMMAND muse_glimmer_gguf_kquant_cpu_test --real)
  set_tests_properties(muse_glimmer.gguf_kquant_cpu_real PROPERTIES
    LABELS "muse_glimmer;cpu;gguf;kernels;real" SKIP_RETURN_CODE 77)
endif()

# GPU (gfx1151): written and compiled; run only by the GPU lane.
gufo_extension_target(
  NAME muse_glimmer_gpu_q4_tiny_test
  SOURCES tests/gpu_q4_tiny_test.cpp ${_muse_glimmer_gguf_oracle}
  LINK_LIBRARIES gufo_muse_legacy_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host
)
if(TARGET muse_glimmer_gpu_q4_tiny_test)
  target_include_directories(muse_glimmer_gpu_q4_tiny_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  # Q3's tiny K-quant fixture (tiny_q4.gguf, tiny_q4_capture.safetensors);
  # exit 77 (skipped) while it is absent.
  add_test(NAME muse_glimmer.gpu.q4_tiny COMMAND muse_glimmer_gpu_q4_tiny_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny")
  set_tests_properties(muse_glimmer.gpu.q4_tiny PROPERTIES
    LABELS "muse_glimmer;gpu;engine;q4;gfx1151" RESOURCE_LOCK muse_glimmer_gpu
    SKIP_RETURN_CODE 77)
endif()

gufo_extension_target(
  NAME muse_glimmer_gpu_q4_kernels_test
  SOURCES tests/gpu_q4_kernels_test.cpp ${_muse_glimmer_gguf_oracle}
  LINK_LIBRARIES gufo_muse_legacy_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host
)
if(TARGET muse_glimmer_gpu_q4_kernels_test)
  target_include_directories(muse_glimmer_gpu_q4_kernels_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  add_test(NAME muse_glimmer.gpu.w4a8 COMMAND muse_glimmer_gpu_q4_kernels_test --w4a8)
  set_tests_properties(muse_glimmer.gpu.w4a8 PROPERTIES
    LABELS "muse_glimmer;gpu;q4;kernels;gfx1151" RESOURCE_LOCK muse_glimmer_gpu
    SKIP_RETURN_CODE 77)
  add_test(NAME muse_glimmer.gpu.q4_kv COMMAND muse_glimmer_gpu_q4_kernels_test --q4-kv)
  set_tests_properties(muse_glimmer.gpu.q4_kv PROPERTIES
    LABELS "muse_glimmer;gpu;q4;kernels;gfx1151" RESOURCE_LOCK muse_glimmer_gpu
    SKIP_RETURN_CODE 77)
  add_test(NAME muse_glimmer.gpu.attention COMMAND muse_glimmer_gpu_q4_kernels_test --attention)
  set_tests_properties(muse_glimmer.gpu.attention PROPERTIES
    LABELS "muse_glimmer;gpu;q4;kernels;gfx1151" RESOURCE_LOCK muse_glimmer_gpu
    SKIP_RETURN_CODE 77)
  add_test(NAME muse_glimmer.gpu.q4_kernels COMMAND muse_glimmer_gpu_q4_kernels_test)
  set_tests_properties(muse_glimmer.gpu.q4_kernels PROPERTIES
    LABELS "muse_glimmer;gpu;q4;kernels;real;gfx1151" RESOURCE_LOCK muse_glimmer_gpu
    SKIP_RETURN_CODE 77)
endif()

gufo_extension_target(
  NAME muse_glimmer_gpu_q4_parity_test
  SOURCES tests/gpu_q4_parity_test.cpp
  LINK_LIBRARIES gufo_muse_legacy_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host
)
if(TARGET muse_glimmer_gpu_q4_parity_test)
  target_include_directories(muse_glimmer_gpu_q4_parity_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  # Reads GUFO_MUSE_GLIMMER_GGUF and GUFO_MUSE_GLIMMER_Q4_REFERENCE; exit 77
  # (skipped) when either is unset.
  add_test(NAME muse_glimmer.gpu.q4_parity COMMAND muse_glimmer_gpu_q4_parity_test)
  set_tests_properties(muse_glimmer.gpu.q4_parity PROPERTIES
    LABELS "muse_glimmer;gpu;parity;q4;real;gfx1151" RESOURCE_LOCK muse_glimmer_gpu
    SKIP_RETURN_CODE 77)
endif()

gufo_extension_target(
  NAME muse_glimmer_q4_probe
  SOURCES tools/muse_glimmer_q4_probe.cpp
  LINK_LIBRARIES gufo_muse_legacy_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host
)
if(TARGET muse_glimmer_q4_probe)
  target_include_directories(muse_glimmer_q4_probe PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
endif()
# ---- end Q2 (muse-q4-engine) -------------------------------------------------

# ---- Q4 draft-core: DFlash drafter files, CPU reference, speculation loop ---
# CPU only. The drafter files and the interface (draft/dflash_files.*,
# draft/drafter.hpp) and the speculation loop (draft/speculation.*) are HIP-free
# and are linked into the provider target by integration (package Q8), after the
# device drafter (Q7) and the engine (Q2) land. dflash_reference.* is
# TEST-ONLY: a source of the test targets below, never of a provider target.
set(_muse_glimmer_draft_files
  "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/draft/dflash_files.cpp")

gufo_extension_target(
  NAME muse_glimmer_dflash_files_test
  SOURCES tests/dflash_files_test.cpp ${_muse_glimmer_draft_files}
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_dflash_files_test)
  target_include_directories(muse_glimmer_dflash_files_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  add_test(NAME muse_glimmer.dflash_files COMMAND muse_glimmer_dflash_files_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny_dflash")
  set_tests_properties(muse_glimmer.dflash_files PROPERTIES
    LABELS "muse_glimmer;cpu;draft")
  # The released header: reads GUFO_MUSE_GLIMMER_GGUF (the directory holding
  # dflash-kquant.gguf); exit 77 (skipped) when it is unset.
  add_test(NAME muse_glimmer.dflash_files_real COMMAND muse_glimmer_dflash_files_test --real)
  set_tests_properties(muse_glimmer.dflash_files_real PROPERTIES
    LABELS "muse_glimmer;cpu;draft;real" SKIP_RETURN_CODE 77)
endif()

# TEST-ONLY: dflash_reference.cpp is never a source of a provider target.
gufo_extension_target(
  NAME muse_glimmer_dflash_reference_tiny_test
  SOURCES
    tests/dflash_reference_tiny_test.cpp
    src/muse_glimmer/draft/dflash_reference.cpp
    third_party/gufo-qwen-kernels/ggml_dequant.cpp
    ${_muse_glimmer_draft_files}
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_dflash_reference_tiny_test)
  target_include_directories(muse_glimmer_dflash_reference_tiny_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  add_test(NAME muse_glimmer.dflash_reference_tiny COMMAND muse_glimmer_dflash_reference_tiny_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny_dflash")
  set_tests_properties(muse_glimmer.dflash_reference_tiny PROPERTIES
    LABELS "muse_glimmer;cpu;draft;reference")
endif()

gufo_extension_target(
  NAME muse_glimmer_speculation_test
  SOURCES
    tests/speculation_test.cpp
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/draft/speculation.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/generation.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/session.cpp"
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_speculation_test)
  target_include_directories(muse_glimmer_speculation_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  add_test(NAME muse_glimmer.speculation COMMAND muse_glimmer_speculation_test)
  set_tests_properties(muse_glimmer.speculation PROPERTIES
    LABELS "muse_glimmer;cpu;draft;session")
endif()
# ---- end Q4 draft-core -----------------------------------------------------

# ---- Q5: the quantized model's runner (provider muse_glimmer_gguf) ---------
# Third provider of the extension, on the same HIP target: probe by GGUF
# architecture, component discovery, the host's speculative contract (dflash2
# backend, --muse-dflash) and the speculative decoding step. The engine and
# the drafter come from packages Q2 and Q7 through runner_seams.cpp, which
# falls back to stand-ins that fail clearly while their headers are absent.
# TEST-ONLY sources: none; every file below is also a provider source.
set(_muse_q5_root "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer")
if(TARGET gufo_muse_legacy_hip)
  target_sources(gufo_muse_legacy_hip PRIVATE
    "${_muse_q5_root}/gguf/components.cpp"
    "${_muse_q5_root}/gguf/spec_decoder.cpp"
    "${_muse_q5_root}/gguf/runner_seams.cpp")
endif()

# CPU: discovery on tiny GGUF headers, the draft-length rules, and the
# speculative step on a scripted engine (draft on and off give equal ids).
gufo_extension_target(
  NAME muse_glimmer_gguf_session_test
  SOURCES
    tests/gguf_session_test.cpp
    "${_muse_q5_root}/gguf/components.cpp"
    "${_muse_q5_root}/gguf/spec_decoder.cpp"
    "${_muse_q5_root}/session.cpp"
    "${_muse_q5_root}/generation.cpp"
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_gguf_session_test)
  target_include_directories(muse_glimmer_gguf_session_test PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME muse_glimmer.gguf_session COMMAND muse_glimmer_gguf_session_test)
  set_tests_properties(muse_glimmer.gguf_session PROPERTIES LABELS "muse_glimmer;cpu;session;gguf")
endif()

# The reasoning control on the template string of the quantized model's GGUF:
# the chat goldens of the released template, rendered by the GGUF's own
# (minified) template. Needs the model's tokenizer files (exit 77 without).
if(TARGET muse_glimmer_tokenizer_test)
  add_test(NAME muse_glimmer.chat_template_gguf COMMAND muse_glimmer_tokenizer_test chat-gguf
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/chat_goldens.json" ""
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/gguf_chat_template.jinja")
  add_test(NAME muse_glimmer.chat_template_gguf_15 COMMAND muse_glimmer_tokenizer_test chat-gguf-15
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/chat_goldens_15.json")
  set_tests_properties(muse_glimmer.chat_template_gguf muse_glimmer.chat_template_gguf_15 PROPERTIES
    LABELS "muse_glimmer;cpu;tokenizer;gguf" SKIP_RETURN_CODE 77)
endif()
# ---- end Q5 ----------------------------------------------------------------

# ---- Q7 (muse-q4-draft-hip): the DFlash drafter on the device --------------
# The device drafter (src/muse_glimmer/draft/hip/, CreateHipDrafter of
# draft/drafter.hpp) and the drafter file binder go into the provider target;
# the runner's seam (gguf/runner_seams.cpp, package Q5) calls them. The
# projections run through the vendored kernels of package Q2 (gguf_ops); the
# drafter's own kernels keep P4's options. dflash_reference.cpp
# and speculation.cpp are TEST-ONLY sources below (the
# provider has its own loop, gguf/spec_decoder.cpp).
set(_muse_q7_draft "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/draft")
if(TARGET gufo_muse_legacy_hip)
  target_sources(gufo_muse_legacy_hip PRIVATE
    "${_muse_q7_draft}/dflash_files.cpp"
    "${_muse_q7_draft}/hip/drafter_plan.cpp")
  gufo_extension_hip_sources(gufo_muse_legacy_hip
    SOURCES
      src/muse_glimmer/draft/hip/draft_ops.hip
      src/muse_glimmer/draft/hip/hip_drafter.hip
    OPTIONS -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt)
endif()

# CPU: the drafter's memory claim (20 KiB of binary16 K/V per position); with
# --real the tensor bytes of the released file (GUFO_MUSE_GLIMMER_GGUF).
gufo_extension_target(
  NAME muse_glimmer_dflash_plan_test
  SOURCES
    tests/dflash_plan_test.cpp
    "${_muse_q7_draft}/hip/drafter_plan.cpp"
    "${_muse_q7_draft}/dflash_files.cpp"
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_dflash_plan_test)
  target_include_directories(muse_glimmer_dflash_plan_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  add_test(NAME muse_glimmer.dflash_plan COMMAND muse_glimmer_dflash_plan_test)
  set_tests_properties(muse_glimmer.dflash_plan PROPERTIES
    LABELS "muse_glimmer;cpu;draft")
  add_test(NAME muse_glimmer.dflash_plan_real COMMAND muse_glimmer_dflash_plan_test --real)
  set_tests_properties(muse_glimmer.dflash_plan_real PROPERTIES
    LABELS "muse_glimmer;cpu;draft;real" SKIP_RETURN_CODE 77)
endif()

# GPU (gfx1151): written and compiled; run only by the GPU lane.
gufo_extension_target(
  NAME muse_glimmer_gpu_dflash_tiny_test
  SOURCES
    tests/gpu_dflash_tiny_test.cpp
    src/muse_glimmer/draft/dflash_reference.cpp
    third_party/gufo-qwen-kernels/ggml_dequant.cpp
    src/muse_glimmer/draft/speculation.cpp
  LINK_LIBRARIES gufo_muse_legacy_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host
)
if(TARGET muse_glimmer_gpu_dflash_tiny_test)
  target_include_directories(muse_glimmer_gpu_dflash_tiny_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  # Part 2 (D1 on the tiny pair) needs package Q3's tiny target
  # (tests/fixtures/tiny/tiny_q4.gguf); without it the test exits 77 after
  # part 1 has passed.
  add_test(NAME muse_glimmer.gpu.dflash_tiny COMMAND muse_glimmer_gpu_dflash_tiny_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny_dflash"
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny")
  set_tests_properties(muse_glimmer.gpu.dflash_tiny PROPERTIES
    LABELS "muse_glimmer;gpu;draft;q4;gfx1151" RESOURCE_LOCK muse_glimmer_gpu
    SKIP_RETURN_CODE 77)
endif()

gufo_extension_target(
  NAME muse_glimmer_gpu_dflash_test
  SOURCES tests/gpu_dflash_test.cpp src/muse_glimmer/draft/speculation.cpp
  LINK_LIBRARIES gufo_muse_legacy_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host
)
if(TARGET muse_glimmer_gpu_dflash_test)
  target_include_directories(muse_glimmer_gpu_dflash_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  # Reads GUFO_MUSE_GLIMMER_GGUF, GUFO_MUSE_GLIMMER_Q4_REFERENCE and
  # GUFO_MUSE_GLIMMER_TOKENIZER; exit 77 (skipped) when one is unset. The
  # bench table is the same binary with --bench (payload muse-q4-dflash).
  add_test(NAME muse_glimmer.gpu.dflash COMMAND muse_glimmer_gpu_dflash_test)
  set_tests_properties(muse_glimmer.gpu.dflash PROPERTIES
    LABELS "muse_glimmer;gpu;draft;q4;real;gfx1151" RESOURCE_LOCK muse_glimmer_gpu
    SKIP_RETURN_CODE 77)
endif()
# ---- end Q7 (muse-q4-draft-hip) ---------------------------------------------

# ---- M5 (muse-quant-2 reuse) ------------------------------------------------
# Prefix reuse by content (Session::Prefill), its evidence. CPU: turn 2 after
# turn 1 against a fresh session on the tiny K-quant GGUF with the FP32
# reference engine and the reference drafter (TEST-ONLY sources: reference.cpp,
# reference_gguf.cpp, dflash_reference.cpp are never provider sources). GPU
# (gfx1151): the same comparison on the device engine; written and compiled,
# run only by the GPU lane.
gufo_extension_target(
  NAME muse_glimmer_session_reuse_test
  SOURCES
    tests/session_reuse_test.cpp
    src/muse_glimmer/reference.cpp
    src/muse_glimmer/reference_gguf.cpp
    src/muse_glimmer/draft/dflash_reference.cpp
    third_party/gufo-qwen-kernels/ggml_dequant.cpp
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/draft/dflash_files.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/gguf/spec_decoder.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/session.cpp"
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/generation.cpp"
    src/muse_glimmer/config.cpp
    src/muse_glimmer/safetensors.cpp
    src/muse_glimmer/model_files.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_session_reuse_test)
  target_include_directories(muse_glimmer_session_reuse_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  set_source_files_properties("${GUFO_EXTENSION_BUILD_ROOT}/third_party/gufo-qwen-kernels/ggml_dequant.cpp"
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  add_test(NAME muse_glimmer.session_reuse COMMAND muse_glimmer_session_reuse_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny"
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny_dflash")
  set_tests_properties(muse_glimmer.session_reuse PROPERTIES
    LABELS "muse_glimmer;cpu;session;reuse")
endif()

gufo_extension_target(
  NAME muse_glimmer_gpu_q4_reuse_test
  SOURCES tests/gpu_q4_reuse_test.cpp
  LINK_LIBRARIES gufo_muse_legacy_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host
)
if(TARGET muse_glimmer_gpu_q4_reuse_test)
  target_include_directories(muse_glimmer_gpu_q4_reuse_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  # Tiny file from the fixture; the real file from GUFO_MUSE_GLIMMER_GGUF_FILE
  # (skipped, not failed, when it is unset). Exit 77 when nothing can run.
  add_test(NAME muse_glimmer.gpu.q4_reuse COMMAND muse_glimmer_gpu_q4_reuse_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny")
  set_tests_properties(muse_glimmer.gpu.q4_reuse PROPERTIES
    LABELS "muse_glimmer;gpu;engine;reuse;q4;real;gfx1151" RESOURCE_LOCK muse_glimmer_gpu
    SKIP_RETURN_CODE 77)
endif()
# ---- end M5 ------------------------------------------------------------------

# ---- M4 (verify) ----
# Package M4 of plan muse-quant-2: row-proportional exact projections and the
# round profile. The vendored narrow kernels (widths 4 and 8,
# third_party/gufo-qwen-kernels/small_batch_rows_wave64.hip) keep the donor's
# option for that file (Gufo src/families/qwen/kernels/CMakeLists.txt:
# -mwavefrontsize64; iterative-ILP stays with the sixteen-row file). Both
# files also use correctly rounded division for the fused SwiGLU epilogue.
# The drafter seam of the provider's
# loop moved from runner_seams.cpp to gguf/drafter_source.cpp, so the CPU test
# muse_glimmer.gguf_session checks it over a scripted drafter.
if(TARGET gufo_muse_legacy_hip)
  gufo_extension_hip_sources(gufo_muse_legacy_hip
    SOURCES third_party/gufo-qwen-kernels/small_batch_rows_wave64.hip
    OPTIONS -mwavefrontsize64 -fhip-fp32-correctly-rounded-divide-sqrt)
  target_sources(gufo_muse_legacy_hip PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/gguf/drafter_source.cpp")
endif()
if(TARGET muse_glimmer_gguf_session_test)
  target_sources(muse_glimmer_gguf_session_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src/muse_glimmer/gguf/drafter_source.cpp")
endif()
# ---- end M4 (verify) ----

# ---- M3 (prefill) -----------------------------------------------------------
# The fast prompt-reading route of the GGUF engine (--muse-prefill fast, off by
# default): per chunk of up to 1,024 rows each matrix is dequantized once to
# BF16 (the vendored block decode, round to nearest even) and multiplied by
# hipBLASLt through native::Blas (docs/MODEL-CONTRACTS.md, "Fast prefill").
# Device code keeps P4's options. The stage timers (gguf/gguf_profile.hpp) are
# header-only.
if(TARGET gufo_muse_legacy_hip)
  gufo_extension_hip_sources(gufo_muse_legacy_hip
    SOURCES src/muse_glimmer/gguf/hip/prefill_fast.hip
    OPTIONS -ffp-contract=off -fhip-fp32-correctly-rounded-divide-sqrt)
endif()

# CPU: the BF16 rounding of the dequantized weights (the kernel's own decode
# compiled for the host) against RoundBf16 of the vendored CPU dequantizer on
# hand-built blocks and every (type, shape) class of the tiny GGUF; the fast
# append split, the memory claim, --muse-prefill and the stage timers. With
# --real the same rounding on every class of the real file
# (GUFO_MUSE_GLIMMER_GGUF_FILE, else GUFO_MUSE_GLIMMER_GGUF; exit 77 without).
gufo_extension_target(
  NAME muse_glimmer_prefill_fast_cpu_test
  SOURCES tests/prefill_fast_cpu_test.cpp ${_muse_glimmer_gguf_cpu} ${_muse_glimmer_gguf_oracle}
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_prefill_fast_cpu_test)
  target_include_directories(muse_glimmer_prefill_fast_cpu_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  set_source_files_properties(
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/prefill_fast_cpu_test.cpp"
    ${_muse_glimmer_gguf_oracle}
    PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
  add_test(NAME muse_glimmer.prefill_fast_cpu COMMAND muse_glimmer_prefill_fast_cpu_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny")
  set_tests_properties(muse_glimmer.prefill_fast_cpu PROPERTIES
    LABELS "muse_glimmer;cpu;gguf;prefill")
  add_test(NAME muse_glimmer.prefill_fast_cpu_real COMMAND muse_glimmer_prefill_fast_cpu_test --real)
  set_tests_properties(muse_glimmer.prefill_fast_cpu_real PROPERTIES
    LABELS "muse_glimmer;cpu;gguf;prefill;real" SKIP_RETURN_CODE 77)
endif()

# GPU (gfx1151): written and compiled; run only by the GPU lane. Gates F-1 to
# F-4, prefill tokens/s of both routes, the 16-row append bits across two
# engines (header of tests/gpu_q4_prefill_test.cpp).
gufo_extension_target(
  NAME muse_glimmer_gpu_q4_prefill_test
  SOURCES tests/gpu_q4_prefill_test.cpp
  LINK_LIBRARIES gufo_muse_legacy_hip gufo_ext_runtime gufo_ext_core gufo_ext_hip hip::host
)
if(TARGET muse_glimmer_gpu_q4_prefill_test)
  target_include_directories(muse_glimmer_gpu_q4_prefill_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src" "${GUFO_EXTENSION_BUILD_ROOT}")
  # Reads GUFO_MUSE_GLIMMER_GGUF_FILE (or GUFO_MUSE_GLIMMER_GGUF) and
  # GUFO_MUSE_GLIMMER_Q4_REFERENCE; exit 77 (skipped) without them.
  add_test(NAME muse_glimmer.gpu.q4_prefill COMMAND muse_glimmer_gpu_q4_prefill_test)
  set_tests_properties(muse_glimmer.gpu.q4_prefill PROPERTIES
    LABELS "muse_glimmer;gpu;prefill;q4;real;gfx1151" RESOURCE_LOCK muse_glimmer_gpu
    SKIP_RETURN_CODE 77)
endif()
# ---- end M3 (prefill) -------------------------------------------------------

install(FILES "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE" "${GUFO_EXTENSION_BUILD_ROOT}/THIRD_PARTY_NOTICES.md"
  "${GUFO_EXTENSION_BUILD_ROOT}/third_party/hymemory-granite-LICENSE-Apache-2.0"
  "${GUFO_EXTENSION_BUILD_ROOT}/third_party/pytorch-LICENSE"
  DESTINATION share/licenses/gufo/extensions/muse_glimmer)

# ---- M6 (bisect): exact CPU run of the llama.cpp graph, layer by layer ------
# TEST-ONLY, like the Q3 reference it is built on. The ctest runs the tool on the
# tiny GGUF and checks every layer's residual against the fixture's capture
# (the same numbers the whole-engine test gates at 1e-5).
gufo_extension_target(
  NAME muse_glimmer_exact_layers
  SOURCES
    tools/reference/exact_layers.cpp
    src/muse_glimmer/reference.cpp
    src/muse_glimmer/reference_gguf.cpp
    third_party/gufo-qwen-kernels/ggml_dequant.cpp
    src/muse_glimmer/config.cpp
    src/muse_glimmer/safetensors.cpp
    src/muse_glimmer/model_files.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET muse_glimmer_exact_layers)
  target_include_directories(muse_glimmer_exact_layers PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}/src")
  target_include_directories(muse_glimmer_exact_layers PRIVATE "${GUFO_EXTENSION_BUILD_ROOT}")
  add_test(NAME muse_glimmer.exact_layers_tiny COMMAND muse_glimmer_exact_layers
    --gguf "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny/tiny_q4.gguf"
    --ids-file "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny/tiny_q4_capture.safetensors"
    --case short --case window --threads 3
    --out "${CMAKE_CURRENT_BINARY_DIR}/exact_layers_tiny.safetensors"
    --compare "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/tiny/tiny_q4_capture.safetensors" --tol 1e-5)
  set_tests_properties(muse_glimmer.exact_layers_tiny PROPERTIES LABELS "muse_glimmer;cpu;reference")
endif()
# ---- end M6 ----------------------------------------------------------------
