#include "PluginProcessor.h"
#include "PluginEditor.h"

//==============================================================================
MeloWaveSamplesProcessor::MeloWaveSamplesProcessor()
    : AudioProcessor (BusesProperties()
                          .withInput ("Input", juce::AudioChannelSet::stereo(), true)
                          .withOutput ("Output", juce::AudioChannelSet::stereo(), true))
{
    formatManager.registerBasicFormats();
    readAheadThread.startThread();
}

MeloWaveSamplesProcessor::~MeloWaveSamplesProcessor()
{
    transport.setSource (nullptr);
    readAheadThread.stopThread (1000);
}

//==============================================================================
void MeloWaveSamplesProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    transport.prepareToPlay (samplesPerBlock, sampleRate);
}

void MeloWaveSamplesProcessor::releaseResources()
{
    transport.releaseResources();
}

bool MeloWaveSamplesProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    auto out = layouts.getMainOutputChannelSet();
    auto in = layouts.getMainInputChannelSet();

    if (out != juce::AudioChannelSet::mono() && out != juce::AudioChannelSet::stereo())
        return false;

    return in.isDisabled() || in == out;
}

void MeloWaveSamplesProcessor::processBlock (juce::AudioBuffer<float>& buffer,
                                              juce::MidiBuffer&)
{
    juce::ScopedNoDenormals noDenormals;

    // Mix the preview on top of whatever passes through the track.
    juce::AudioBuffer<float> preview (buffer.getNumChannels(), buffer.getNumSamples());
    preview.clear();

    juce::AudioSourceChannelInfo info (&preview, 0, preview.getNumSamples());
    transport.getNextAudioBlock (info);

    auto gain = previewGain.load();
    for (int channel = 0; channel < buffer.getNumChannels(); ++channel)
        buffer.addFrom (channel, 0, preview, juce::jmin (channel, preview.getNumChannels() - 1),
                        0, buffer.getNumSamples(), gain);
}

//==============================================================================
void MeloWaveSamplesProcessor::loadPreview (const juce::File& file)
{
    if (file == previewFile && readerSource != nullptr)
        return;

    transport.stop();
    transport.setSource (nullptr);
    readerSource.reset();
    previewFile = file;

    if (auto* reader = formatManager.createReaderFor (file))
    {
        readerSource = std::make_unique<juce::AudioFormatReaderSource> (reader, true);
        readerSource->setLooping (previewLooping.load());
        transport.setSource (readerSource.get(), 32768, &readAheadThread,
                             reader->sampleRate);
        transport.setPosition (0.0);
    }
}

void MeloWaveSamplesProcessor::playPreview()
{
    if (readerSource != nullptr)
    {
        if (transport.hasStreamFinished())
            transport.setPosition (0.0);
        transport.start();
    }
}

void MeloWaveSamplesProcessor::stopPreview()
{
    transport.stop();
    transport.setPosition (0.0);
}

void MeloWaveSamplesProcessor::togglePreview()
{
    if (transport.isPlaying())
        transport.stop();
    else
        playPreview();
}

bool MeloWaveSamplesProcessor::isPreviewPlaying() const
{
    return transport.isPlaying();
}

double MeloWaveSamplesProcessor::getPreviewPositionSeconds() const
{
    return transport.getCurrentPosition();
}

void MeloWaveSamplesProcessor::setPreviewPositionSeconds (double seconds)
{
    transport.setPosition (juce::jlimit (0.0, getPreviewLengthSeconds(), seconds));
}

double MeloWaveSamplesProcessor::getPreviewLengthSeconds() const
{
    return transport.getLengthInSeconds();
}

void MeloWaveSamplesProcessor::setPreviewLooping (bool shouldLoop) noexcept
{
    previewLooping.store (shouldLoop);
    if (readerSource != nullptr)
        readerSource->setLooping (shouldLoop);
}

//==============================================================================
void MeloWaveSamplesProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    juce::ValueTree state ("MeloWaveSamples");
    state.setProperty ("previewGain", previewGain.load(), nullptr);
    state.setProperty ("previewLooping", previewLooping.load(), nullptr);

    if (auto xml = state.createXml())
        copyXmlToBinary (*xml, destData);
}

void MeloWaveSamplesProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    if (auto xml = getXmlFromBinary (data, sizeInBytes))
    {
        auto state = juce::ValueTree::fromXml (*xml);
        previewGain.store ((float) state.getProperty ("previewGain", 0.8));
        setPreviewLooping ((bool) state.getProperty ("previewLooping", true));
    }
}

//==============================================================================
juce::AudioProcessorEditor* MeloWaveSamplesProcessor::createEditor()
{
    return new MeloWaveSamplesEditor (*this);
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new MeloWaveSamplesProcessor();
}
