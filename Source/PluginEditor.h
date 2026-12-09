#pragma once

#include <juce_audio_utils/juce_audio_utils.h>
#include "PluginProcessor.h"

//==============================================================================
namespace MeloWaveColours
{
    inline const juce::Colour background { 0xff14161c };
    inline const juce::Colour panel { 0xff1d2029 };
    inline const juce::Colour panelLight { 0xff262a36 };
    inline const juce::Colour accent { 0xff35c4d8 };
    inline const juce::Colour accentWarm { 0xffff8a4c };
    inline const juce::Colour text { 0xffe8eaf0 };
    inline const juce::Colour textDim { 0xff9aa1b1 };
}

class MeloWaveLookAndFeel : public juce::LookAndFeel_V4
{
public:
    MeloWaveLookAndFeel();
    void drawButtonBackground (juce::Graphics&, juce::Button&, const juce::Colour&,
                               bool shouldDrawButtonAsHighlighted, bool shouldDrawButtonAsDown) override;
    void drawComboBox (juce::Graphics&, int width, int height, bool isButtonDown,
                       int buttonX, int buttonY, int buttonW, int buttonH, juce::ComboBox&) override;
};

//==============================================================================
class WaveformComponent : public juce::Component,
                          private juce::ChangeListener
{
public:
    WaveformComponent (MeloWaveSamplesProcessor& processor);
    ~WaveformComponent() override;

    void setFile (const juce::File& file);
    void paint (juce::Graphics&) override;
    void mouseDown (const juce::MouseEvent&) override;
    void mouseDrag (const juce::MouseEvent&) override;

private:
    void changeListenerCallback (juce::ChangeBroadcaster*) override;
    void seekFromMouse (const juce::MouseEvent&);

    MeloWaveSamplesProcessor& processor;
    juce::AudioThumbnail thumbnail;
    juce::File currentFile;
    bool dragStarted = false;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (WaveformComponent)
};

//==============================================================================
class SampleRowComponent : public juce::Component
{
public:
    std::function<void (int)> onSelect;
    std::function<void (int)> onToggleFavourite;

    void setSample (int rowIndex, const SampleInfo& sample, bool isFavourite);
    void setSelected (bool shouldBeSelected);
    void paint (juce::Graphics&) override;
    void mouseDown (const juce::MouseEvent&) override;
    void mouseDrag (const juce::MouseEvent&) override;
    void mouseDoubleClick (const juce::MouseEvent&) override;

private:
    int row = -1;
    SampleInfo info;
    bool favourite = false;
    bool selected = false;
    bool dragStarted = false;
};

//==============================================================================
class MeloWaveSamplesEditor : public juce::AudioProcessorEditor,
                              public juce::DragAndDropContainer,
                              private juce::ListBoxModel,
                              private juce::Timer
{
public:
    explicit MeloWaveSamplesEditor (MeloWaveSamplesProcessor&);
    ~MeloWaveSamplesEditor() override;

    void paint (juce::Graphics&) override;
    void resized() override;
    bool keyPressed (const juce::KeyPress&) override;

private:
    int getNumRows() override;
    juce::Component* refreshComponentForRow (int rowNumber, bool isRowSelected,
                                             juce::Component* existingComponentToUpdate) override;
    void paintListBoxItem (int, juce::Graphics&, int, int, bool) override {}

    void timerCallback() override;
    void refreshFilters();
    void applyFilters();
    void selectRow (int row, bool startPlaying);
    const SampleInfo* sampleForRow (int row) const;
    void updateStatusLabel();

    MeloWaveSamplesProcessor& processor;
    MeloWaveLookAndFeel lookAndFeel;

    juce::Label titleLabel;
    juce::TextEditor searchBox;
    juce::ComboBox categoryBox, keyBox, typeBox;
    juce::ToggleButton favouritesToggle { "Favourites" };
    juce::TextButton addFolderButton { "Add folder..." };
    juce::TextButton rescanButton { "Rescan" };
    juce::ListBox sampleList;
    WaveformComponent waveform;
    juce::TextButton playButton { "Play" };
    juce::ToggleButton loopToggle { "Loop" };
    juce::Slider gainSlider;
    juce::Label sampleNameLabel;
    juce::Label statusLabel;
    juce::Label hintLabel;

    juce::Array<int> filteredIndices;
    int selectedRow = -1;
    std::unique_ptr<juce::FileChooser> fileChooser;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MeloWaveSamplesEditor)
};
