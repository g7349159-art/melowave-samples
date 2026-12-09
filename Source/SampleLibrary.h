#pragma once

#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_core/juce_core.h>
#include <juce_gui_basics/juce_gui_basics.h>

//==============================================================================
struct SampleInfo
{
    juce::File file;
    juce::String name;
    juce::String category;
    juce::String key;            // e.g. "Am", may be empty
    double bpm = 0.0;            // 0 = one-shot / unknown
    double durationSeconds = 0.0;
    juce::StringArray tags;

    bool isLoop() const noexcept { return bpm > 0.0; }
};

//==============================================================================
/** Scans folders for audio files, enriches them with metadata.json data when
    available, and keeps the user's favourites and extra folders persisted. */
class SampleLibrary : private juce::Thread
{
public:
    SampleLibrary();
    ~SampleLibrary() override;

    /** Called on the message thread when a scan has finished. */
    std::function<void()> onLibraryChanged;

    void startScan();
    bool isScanning() const noexcept { return isThreadRunning(); }

    const juce::Array<SampleInfo>& getSamples() const noexcept { return samples; }
    juce::StringArray getCategories() const;
    juce::StringArray getKeys() const;

    void addFolder (const juce::File& folder);
    juce::Array<juce::File> getSearchRoots() const;

    bool isFavourite (const juce::File& file) const;
    void toggleFavourite (const juce::File& file);

private:
    void run() override;
    void scanRoot (const juce::File& root, juce::Array<SampleInfo>& results,
                   std::set<juce::String>& seenPaths);
    /** Loads every metadata.json found under root (one per pack folder),
        keyed by path relative to root, plus a unique-filename fallback. */
    void loadMetadata (const juce::File& root,
                       std::map<juce::String, SampleInfo>& byRelativePath,
                       std::map<juce::String, SampleInfo>& byUniqueFileName);
    static juce::String guessCategory (const juce::File& file);
    static void parseNameHints (SampleInfo& info);

    juce::AudioFormatManager formatManager;
    juce::Array<SampleInfo> samples;
    juce::Array<juce::File> userFolders;
    juce::StringArray favouritePaths;
    std::unique_ptr<juce::PropertiesFile> properties;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (SampleLibrary)
};
