#pragma once

#include <juce_audio_processors/juce_audio_processors.h>
#include <juce_audio_utils/juce_audio_utils.h>
#include "SampleLibrary.h"

//==============================================================================
class MeloWaveSamplesProcessor : public juce::AudioProcessor
{
public:
    MeloWaveSamplesProcessor();
    ~MeloWaveSamplesProcessor() override;

    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override;
    bool isBusesLayoutSupported (const BusesLayout& layouts) const override;
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return "MeloWave Samples"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 0.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock& destData) override;
    void setStateInformation (const void* data, int sizeInBytes) override;

    //==========================================================================
    // Preview playback (called from the editor)
    void loadPreview (const juce::File& file);
    void playPreview();
    void stopPreview();
    void togglePreview();
    bool isPreviewPlaying() const;
    double getPreviewPositionSeconds() const;
    void setPreviewPositionSeconds (double seconds);
    double getPreviewLengthSeconds() const;
    juce::File getPreviewFile() const { return previewFile; }

    void setPreviewGain (float gain) noexcept { previewGain.store (gain); }
    float getPreviewGain() const noexcept { return previewGain.load(); }
    void setPreviewLooping (bool shouldLoop) noexcept;
    bool isPreviewLooping() const noexcept { return previewLooping.load(); }

    SampleLibrary& getLibrary() noexcept { return library; }
    juce::AudioFormatManager& getFormatManager() noexcept { return formatManager; }
    juce::AudioThumbnailCache& getThumbnailCache() noexcept { return thumbnailCache; }

private:
    SampleLibrary library;
    juce::AudioFormatManager formatManager;
    juce::AudioThumbnailCache thumbnailCache { 8 };
    juce::TimeSliceThread readAheadThread { "MeloWave preview reader" };
    juce::AudioTransportSource transport;
    std::unique_ptr<juce::AudioFormatReaderSource> readerSource;
    juce::File previewFile;

    std::atomic<float> previewGain { 0.8f };
    std::atomic<bool> previewLooping { true };

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MeloWaveSamplesProcessor)
};
