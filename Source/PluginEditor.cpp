#include "PluginEditor.h"

using namespace MeloWaveColours;

//==============================================================================
MeloWaveLookAndFeel::MeloWaveLookAndFeel()
{
    setColour (juce::ResizableWindow::backgroundColourId, background);
    setColour (juce::Label::textColourId, text);
    setColour (juce::TextEditor::backgroundColourId, panel);
    setColour (juce::TextEditor::textColourId, text);
    setColour (juce::TextEditor::outlineColourId, panelLight);
    setColour (juce::TextEditor::focusedOutlineColourId, accent);
    setColour (juce::ComboBox::backgroundColourId, panel);
    setColour (juce::ComboBox::textColourId, text);
    setColour (juce::ComboBox::outlineColourId, panelLight);
    setColour (juce::ComboBox::arrowColourId, accent);
    setColour (juce::PopupMenu::backgroundColourId, panel);
    setColour (juce::PopupMenu::textColourId, text);
    setColour (juce::PopupMenu::highlightedBackgroundColourId, accent.withAlpha (0.35f));
    setColour (juce::ListBox::backgroundColourId, panel);
    setColour (juce::ListBox::outlineColourId, panelLight);
    setColour (juce::TextButton::buttonColourId, panelLight);
    setColour (juce::TextButton::buttonOnColourId, accent);
    setColour (juce::TextButton::textColourOffId, text);
    setColour (juce::TextButton::textColourOnId, background);
    setColour (juce::ToggleButton::textColourId, text);
    setColour (juce::ToggleButton::tickColourId, accent);
    setColour (juce::ToggleButton::tickDisabledColourId, textDim);
    setColour (juce::Slider::backgroundColourId, panelLight);
    setColour (juce::Slider::trackColourId, accent);
    setColour (juce::Slider::thumbColourId, text);
    setColour (juce::ScrollBar::thumbColourId, panelLight);
}

void MeloWaveLookAndFeel::drawButtonBackground (juce::Graphics& g, juce::Button& button,
                                                const juce::Colour& backgroundColour,
                                                bool shouldDrawButtonAsHighlighted,
                                                bool shouldDrawButtonAsDown)
{
    auto bounds = button.getLocalBounds().toFloat().reduced (0.5f);
    auto colour = backgroundColour;

    if (shouldDrawButtonAsDown)
        colour = colour.brighter (0.15f);
    else if (shouldDrawButtonAsHighlighted)
        colour = colour.brighter (0.08f);

    g.setColour (colour);
    g.fillRoundedRectangle (bounds, 6.0f);
}

void MeloWaveLookAndFeel::drawComboBox (juce::Graphics& g, int width, int height, bool,
                                        int, int, int, int, juce::ComboBox& box)
{
    auto bounds = juce::Rectangle<float> (0.0f, 0.0f, (float) width, (float) height);
    g.setColour (box.findColour (juce::ComboBox::backgroundColourId));
    g.fillRoundedRectangle (bounds.reduced (0.5f), 6.0f);
    g.setColour (box.findColour (juce::ComboBox::outlineColourId));
    g.drawRoundedRectangle (bounds.reduced (0.5f), 6.0f, 1.0f);
}

//==============================================================================
WaveformComponent::WaveformComponent (MeloWaveSamplesProcessor& p)
    : processor (p),
      thumbnail (512, p.getFormatManager(), p.getThumbnailCache())
{
    thumbnail.addChangeListener (this);
}

WaveformComponent::~WaveformComponent()
{
    thumbnail.removeChangeListener (this);
}

void WaveformComponent::setFile (const juce::File& file)
{
    currentFile = file;
    thumbnail.setSource (file.existsAsFile() ? new juce::FileInputSource (file) : nullptr);
    repaint();
}

void WaveformComponent::changeListenerCallback (juce::ChangeBroadcaster*)
{
    repaint();
}

void WaveformComponent::paint (juce::Graphics& g)
{
    auto bounds = getLocalBounds().toFloat();
    g.setColour (panel);
    g.fillRoundedRectangle (bounds, 8.0f);

    if (thumbnail.getTotalLength() > 0.0)
    {
        g.setColour (accent.withAlpha (0.85f));
        thumbnail.drawChannels (g, getLocalBounds().reduced (6, 8), 0.0,
                                thumbnail.getTotalLength(), 1.0f);

        auto length = processor.getPreviewLengthSeconds();
        if (length > 0.0)
        {
            auto proportion = (float) (processor.getPreviewPositionSeconds() / length);
            auto x = 6.0f + proportion * (bounds.getWidth() - 12.0f);
            g.setColour (accentWarm);
            g.fillRect (x, 4.0f, 2.0f, bounds.getHeight() - 8.0f);
        }
    }
    else
    {
        g.setColour (textDim);
        g.setFont (juce::FontOptions (13.0f));
        g.drawText ("Select a sample to preview it", getLocalBounds(),
                    juce::Justification::centred);
    }
}

void WaveformComponent::seekFromMouse (const juce::MouseEvent& e)
{
    auto length = processor.getPreviewLengthSeconds();
    if (length <= 0.0)
        return;

    auto proportion = juce::jlimit (0.0f, 1.0f,
                                    (float) (e.x - 6) / (float) juce::jmax (1, getWidth() - 12));
    processor.setPreviewPositionSeconds (proportion * length);
    repaint();
}

void WaveformComponent::mouseDown (const juce::MouseEvent& e)
{
    dragStarted = false;
    seekFromMouse (e);
}

void WaveformComponent::mouseDrag (const juce::MouseEvent& e)
{
    if (! dragStarted && e.getDistanceFromDragStart() > 10 && currentFile.existsAsFile())
    {
        dragStarted = true;
        if (auto* container = juce::DragAndDropContainer::findParentDragContainerFor (this))
            container->performExternalDragDropOfFiles ({ currentFile.getFullPathName() }, true, this);
    }
}

//==============================================================================
void SampleRowComponent::setSample (int rowIndex, const SampleInfo& sample, bool isFavourite)
{
    row = rowIndex;
    info = sample;
    favourite = isFavourite;
    repaint();
}

void SampleRowComponent::setSelected (bool shouldBeSelected)
{
    if (selected != shouldBeSelected)
    {
        selected = shouldBeSelected;
        repaint();
    }
}

void SampleRowComponent::paint (juce::Graphics& g)
{
    auto bounds = getLocalBounds();

    if (selected)
    {
        g.setColour (accent.withAlpha (0.22f));
        g.fillRect (bounds);
    }

    // Favourite star
    auto starArea = bounds.removeFromLeft (30);
    g.setColour (favourite ? accentWarm : textDim.withAlpha (0.5f));
    g.setFont (juce::FontOptions (16.0f));
    g.drawText (juce::String::charToString (0x2605), starArea, juce::Justification::centred);

    // Meta column (right)
    auto metaArea = bounds.removeFromRight (210);
    juce::StringArray meta;
    if (info.bpm > 0.0)
        meta.add (juce::String ((int) std::round (info.bpm)) + " BPM");
    if (info.key.isNotEmpty())
        meta.add (info.key);
    if (info.durationSeconds > 0.0)
        meta.add (juce::String (info.durationSeconds, 1) + " s");

    g.setColour (textDim);
    g.setFont (juce::FontOptions (12.0f));
    g.drawText (meta.joinIntoString ("  -  "), metaArea.reduced (4, 0),
                juce::Justification::centredRight);

    // Name + category
    auto textArea = bounds.reduced (6, 3);
    g.setColour (text);
    g.setFont (juce::FontOptions (14.0f));
    g.drawText (info.name, textArea.removeFromTop (textArea.getHeight() / 2 + 2),
                juce::Justification::bottomLeft, true);
    g.setColour (textDim);
    g.setFont (juce::FontOptions (11.0f));
    g.drawText (info.category, textArea, juce::Justification::topLeft, true);
}

void SampleRowComponent::mouseDown (const juce::MouseEvent& e)
{
    dragStarted = false;

    if (e.x < 30)
    {
        if (onToggleFavourite)
            onToggleFavourite (row);
        return;
    }

    if (onSelect)
        onSelect (row);
}

void SampleRowComponent::mouseDrag (const juce::MouseEvent& e)
{
    if (! dragStarted && e.getDistanceFromDragStart() > 8 && info.file.existsAsFile())
    {
        dragStarted = true;
        if (auto* container = juce::DragAndDropContainer::findParentDragContainerFor (this))
            container->performExternalDragDropOfFiles ({ info.file.getFullPathName() }, true, this);
    }
}

void SampleRowComponent::mouseDoubleClick (const juce::MouseEvent&)
{
    if (onSelect)
        onSelect (row);
}

//==============================================================================
MeloWaveSamplesEditor::MeloWaveSamplesEditor (MeloWaveSamplesProcessor& p)
    : AudioProcessorEditor (&p),
      processor (p),
      waveform (p)
{
    setLookAndFeel (&lookAndFeel);
    setWantsKeyboardFocus (true);

    titleLabel.setText ("MeloWave Samples", juce::dontSendNotification);
    titleLabel.setFont (juce::FontOptions (20.0f, juce::Font::bold));
    titleLabel.setColour (juce::Label::textColourId, accent);
    addAndMakeVisible (titleLabel);

    searchBox.setTextToShowWhenEmpty ("Search samples, tags...", textDim);
    searchBox.onTextChange = [this] { applyFilters(); };
    addAndMakeVisible (searchBox);

    categoryBox.addItem ("All categories", 1);
    categoryBox.setSelectedId (1, juce::dontSendNotification);
    categoryBox.onChange = [this] { applyFilters(); };
    addAndMakeVisible (categoryBox);

    keyBox.addItem ("All keys", 1);
    keyBox.setSelectedId (1, juce::dontSendNotification);
    keyBox.onChange = [this] { applyFilters(); };
    addAndMakeVisible (keyBox);

    typeBox.addItem ("Loops & one-shots", 1);
    typeBox.addItem ("Loops only", 2);
    typeBox.addItem ("One-shots only", 3);
    typeBox.setSelectedId (1, juce::dontSendNotification);
    typeBox.onChange = [this] { applyFilters(); };
    addAndMakeVisible (typeBox);

    favouritesToggle.onClick = [this] { applyFilters(); };
    addAndMakeVisible (favouritesToggle);

    addFolderButton.onClick = [this]
    {
        fileChooser = std::make_unique<juce::FileChooser> (
            "Choose a folder of samples",
            juce::File::getSpecialLocation (juce::File::userDocumentsDirectory));

        fileChooser->launchAsync (juce::FileBrowserComponent::openMode
                                      | juce::FileBrowserComponent::canSelectDirectories,
                                  [this] (const juce::FileChooser& chooser)
                                  {
                                      auto folder = chooser.getResult();
                                      if (folder.isDirectory())
                                          processor.getLibrary().addFolder (folder);
                                  });
    };
    addAndMakeVisible (addFolderButton);

    rescanButton.onClick = [this]
    {
        processor.getLibrary().startScan();
        updateStatusLabel();
    };
    addAndMakeVisible (rescanButton);

    sampleList.setModel (this);
    sampleList.setRowHeight (44);
    sampleList.setMultipleSelectionEnabled (false);
    addAndMakeVisible (sampleList);

    addAndMakeVisible (waveform);

    playButton.onClick = [this] { processor.togglePreview(); };
    addAndMakeVisible (playButton);

    loopToggle.setToggleState (processor.isPreviewLooping(), juce::dontSendNotification);
    loopToggle.onClick = [this] { processor.setPreviewLooping (loopToggle.getToggleState()); };
    addAndMakeVisible (loopToggle);

    gainSlider.setSliderStyle (juce::Slider::LinearHorizontal);
    gainSlider.setTextBoxStyle (juce::Slider::NoTextBox, false, 0, 0);
    gainSlider.setRange (0.0, 1.0);
    gainSlider.setValue (processor.getPreviewGain(), juce::dontSendNotification);
    gainSlider.onValueChange = [this] { processor.setPreviewGain ((float) gainSlider.getValue()); };
    addAndMakeVisible (gainSlider);

    sampleNameLabel.setFont (juce::FontOptions (14.0f, juce::Font::bold));
    addAndMakeVisible (sampleNameLabel);

    statusLabel.setColour (juce::Label::textColourId, textDim);
    statusLabel.setFont (juce::FontOptions (12.0f));
    addAndMakeVisible (statusLabel);

    hintLabel.setText ("Drag a sample into your DAW - Space: play/stop - Arrows: navigate",
                       juce::dontSendNotification);
    hintLabel.setColour (juce::Label::textColourId, textDim);
    hintLabel.setFont (juce::FontOptions (11.0f));
    addAndMakeVisible (hintLabel);

    processor.getLibrary().onLibraryChanged = [this]
    {
        refreshFilters();
        updateStatusLabel();
    };

    setResizable (true, true);
    setSize (980, 620);
    setResizeLimits (720, 460, 2400, 1600);

    processor.getLibrary().startScan();
    refreshFilters();
    updateStatusLabel();
    startTimerHz (20);
}

MeloWaveSamplesEditor::~MeloWaveSamplesEditor()
{
    stopTimer();
    processor.getLibrary().onLibraryChanged = nullptr;
    setLookAndFeel (nullptr);
}

//==============================================================================
void MeloWaveSamplesEditor::paint (juce::Graphics& g)
{
    g.fillAll (background);
}

void MeloWaveSamplesEditor::resized()
{
    auto bounds = getLocalBounds().reduced (14);

    auto header = bounds.removeFromTop (34);
    titleLabel.setBounds (header.removeFromLeft (240));
    rescanButton.setBounds (header.removeFromRight (90).reduced (2));
    addFolderButton.setBounds (header.removeFromRight (130).reduced (2));

    bounds.removeFromTop (8);
    auto filters = bounds.removeFromTop (32);
    searchBox.setBounds (filters.removeFromLeft (300).reduced (2));
    categoryBox.setBounds (filters.removeFromLeft (170).reduced (2));
    keyBox.setBounds (filters.removeFromLeft (110).reduced (2));
    typeBox.setBounds (filters.removeFromLeft (170).reduced (2));
    favouritesToggle.setBounds (filters.reduced (2));

    bounds.removeFromTop (8);
    auto footer = bounds.removeFromBottom (118);
    sampleList.setBounds (bounds);

    sampleNameLabel.setBounds (footer.removeFromTop (22));
    waveform.setBounds (footer.removeFromTop (56));
    footer.removeFromTop (6);

    auto transport = footer.removeFromTop (30);
    playButton.setBounds (transport.removeFromLeft (90).reduced (2));
    loopToggle.setBounds (transport.removeFromLeft (80).reduced (2));
    gainSlider.setBounds (transport.removeFromLeft (180).reduced (2));
    statusLabel.setBounds (transport.reduced (4, 2));

    hintLabel.setBounds (footer);
}

//==============================================================================
int MeloWaveSamplesEditor::getNumRows()
{
    return filteredIndices.size();
}

juce::Component* MeloWaveSamplesEditor::refreshComponentForRow (int rowNumber, bool isRowSelected,
                                                                juce::Component* existingComponentToUpdate)
{
    auto* rowComponent = dynamic_cast<SampleRowComponent*> (existingComponentToUpdate);
    if (rowComponent == nullptr)
        rowComponent = new SampleRowComponent();

    if (auto* sample = sampleForRow (rowNumber))
    {
        rowComponent->setSample (rowNumber, *sample,
                                 processor.getLibrary().isFavourite (sample->file));
        rowComponent->setSelected (isRowSelected || rowNumber == selectedRow);
        rowComponent->onSelect = [this] (int row) { selectRow (row, true); };
        rowComponent->onToggleFavourite = [this] (int row)
        {
            if (auto* s = sampleForRow (row))
                processor.getLibrary().toggleFavourite (s->file);
        };
    }

    return rowComponent;
}

const SampleInfo* MeloWaveSamplesEditor::sampleForRow (int row) const
{
    if (row < 0 || row >= filteredIndices.size())
        return nullptr;

    auto index = filteredIndices[row];
    auto& samples = processor.getLibrary().getSamples();
    return index >= 0 && index < samples.size() ? &samples.getReference (index) : nullptr;
}

void MeloWaveSamplesEditor::selectRow (int row, bool startPlaying)
{
    selectedRow = row;
    sampleList.selectRow (row, false, true);

    if (auto* sample = sampleForRow (row))
    {
        processor.loadPreview (sample->file);
        waveform.setFile (sample->file);

        juce::StringArray title { sample->name };
        if (sample->bpm > 0.0)
            title.add (juce::String ((int) std::round (sample->bpm)) + " BPM");
        if (sample->key.isNotEmpty())
            title.add (sample->key);
        sampleNameLabel.setText (title.joinIntoString ("  -  "), juce::dontSendNotification);

        if (startPlaying)
            processor.playPreview();
    }

    sampleList.repaint();
}

//==============================================================================
void MeloWaveSamplesEditor::refreshFilters()
{
    auto selectedCategory = categoryBox.getText();
    auto selectedKey = keyBox.getText();

    auto restoreSelection = [] (juce::ComboBox& box, const juce::String& previousText)
    {
        for (int i = 0; i < box.getNumItems(); ++i)
            if (box.getItemText (i) == previousText)
            {
                box.setSelectedItemIndex (i, juce::dontSendNotification);
                return;
            }
        box.setSelectedId (1, juce::dontSendNotification);
    };

    categoryBox.clear (juce::dontSendNotification);
    categoryBox.addItem ("All categories", 1);
    int id = 2;
    for (auto& category : processor.getLibrary().getCategories())
        categoryBox.addItem (category, id++);
    restoreSelection (categoryBox, selectedCategory);

    keyBox.clear (juce::dontSendNotification);
    keyBox.addItem ("All keys", 1);
    id = 2;
    for (auto& key : processor.getLibrary().getKeys())
        keyBox.addItem (key, id++);
    restoreSelection (keyBox, selectedKey);

    applyFilters();
}

void MeloWaveSamplesEditor::applyFilters()
{
    filteredIndices.clearQuick();

    auto search = searchBox.getText().trim().toLowerCase();
    auto category = categoryBox.getSelectedId() > 1 ? categoryBox.getText() : juce::String();
    auto key = keyBox.getSelectedId() > 1 ? keyBox.getText() : juce::String();
    auto type = typeBox.getSelectedId();
    auto favouritesOnly = favouritesToggle.getToggleState();

    auto& samples = processor.getLibrary().getSamples();
    for (int i = 0; i < samples.size(); ++i)
    {
        auto& s = samples.getReference (i);

        if (category.isNotEmpty() && s.category != category)
            continue;
        if (key.isNotEmpty() && s.key != key)
            continue;
        if (type == 2 && ! s.isLoop())
            continue;
        if (type == 3 && s.isLoop())
            continue;
        if (favouritesOnly && ! processor.getLibrary().isFavourite (s.file))
            continue;
        if (search.isNotEmpty())
        {
            auto haystack = (s.name + " " + s.category + " " + s.key + " "
                             + s.tags.joinIntoString (" ")).toLowerCase();
            if (! haystack.contains (search))
                continue;
        }

        filteredIndices.add (i);
    }

    selectedRow = -1;
    sampleList.updateContent();
    sampleList.repaint();
    updateStatusLabel();
}

void MeloWaveSamplesEditor::updateStatusLabel()
{
    auto total = processor.getLibrary().getSamples().size();
    auto shown = filteredIndices.size();

    juce::String text;
    if (processor.getLibrary().isScanning())
        text = "Scanning sample folders...";
    else if (total == 0)
        text = "No samples found - use \"Add folder...\" to add your own";
    else
        text = juce::String (shown) + " of " + juce::String (total) + " samples";

    statusLabel.setText (text, juce::dontSendNotification);
}

//==============================================================================
void MeloWaveSamplesEditor::timerCallback()
{
    playButton.setButtonText (processor.isPreviewPlaying() ? "Stop" : "Play");
    waveform.repaint();

    if (processor.getLibrary().isScanning())
        updateStatusLabel();
}

bool MeloWaveSamplesEditor::keyPressed (const juce::KeyPress& key)
{
    if (key == juce::KeyPress::spaceKey)
    {
        processor.togglePreview();
        return true;
    }

    if (key == juce::KeyPress::downKey && selectedRow + 1 < getNumRows())
    {
        selectRow (selectedRow + 1, true);
        return true;
    }

    if (key == juce::KeyPress::upKey && selectedRow > 0)
    {
        selectRow (selectedRow - 1, true);
        return true;
    }

    return false;
}
