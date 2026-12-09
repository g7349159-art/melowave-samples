cmake_minimum_required(VERSION 3.22)

project(MeloWaveSamples VERSION 1.0.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# JUCE: use the local copy when present, otherwise fetch it (CI friendly).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/libs/JUCE/CMakeLists.txt")
    add_subdirectory(libs/JUCE)
else()
    include(FetchContent)
    FetchContent_Declare(JUCE
        GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
        GIT_TAG 8.0.4
        GIT_SHALLOW TRUE)
    FetchContent_MakeAvailable(JUCE)
endif()

juce_add_plugin(MeloWaveSamples
    COMPANY_NAME "MeloWave Studio"
    COMPANY_WEBSITE "https://melowawestudio.netlify.app"
    BUNDLE_ID "com.melowavestudio.melowavesamples"
    PLUGIN_MANUFACTURER_CODE Mlwv
    PLUGIN_CODE MlSm
    FORMATS VST3 Standalone AU
    PRODUCT_NAME "MeloWave Samples"
    DESCRIPTION "Royalty-free sample browser with preview and drag-and-drop into your DAW"
    IS_SYNTH FALSE
    NEEDS_MIDI_INPUT FALSE
    NEEDS_MIDI_OUTPUT FALSE
    IS_MIDI_EFFECT FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS TRUE
    COPY_PLUGIN_AFTER_BUILD FALSE
    VST3_CATEGORIES "Instrument" "Tools"
    AU_MAIN_TYPE "kAudioUnitType_Effect")

target_sources(MeloWaveSamples
    PRIVATE
        Source/PluginProcessor.cpp
        Source/PluginEditor.cpp
        Source/SampleLibrary.cpp)

target_compile_definitions(MeloWaveSamples
    PUBLIC
        JUCE_WEB_BROWSER=0
        JUCE_USE_CURL=0
        JUCE_VST3_CAN_REPLACE_VST2=0
        JUCE_DISPLAY_SPLASH_SCREEN=0)

target_link_libraries(MeloWaveSamples
    PRIVATE
        juce::juce_audio_utils
        juce::juce_audio_formats
        juce::juce_audio_processors
        juce::juce_gui_basics
    PUBLIC
        juce::juce_recommended_config_flags
        juce::juce_recommended_lto_flags
        juce::juce_recommended_warning_flags)

# Ship the bundled sample bank next to the built artefacts so the plugin
# finds it out of the box (it also lets users add their own folders).
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Samples")
    add_custom_command(TARGET MeloWaveSamples_Standalone POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_CURRENT_SOURCE_DIR}/Samples"
            "$<TARGET_FILE_DIR:MeloWaveSamples_Standalone>/Samples"
        COMMENT "Copying sample bank next to the standalone app")

    add_custom_command(TARGET MeloWaveSamples_VST3 POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${CMAKE_CURRENT_SOURCE_DIR}/Samples"
            "$<TARGET_FILE_DIR:MeloWaveSamples_VST3>/Samples"
        COMMENT "Copying sample bank next to the VST3")
endif()
