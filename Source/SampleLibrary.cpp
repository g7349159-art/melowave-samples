#include "SampleLibrary.h"

//==============================================================================
SampleLibrary::SampleLibrary()
    : juce::Thread ("MeloWave sample scanner")
{
    formatManager.registerBasicFormats();

    juce::PropertiesFile::Options options;
    options.applicationName = "MeloWaveSamples";
    options.folderName = "MeloWaveSamples";
    options.filenameSuffix = ".settings";
    options.osxLibrarySubFolder = "Application Support";
    properties = std::make_unique<juce::PropertiesFile> (options);

    for (auto& path : juce::StringArray::fromTokens (properties->getValue ("favourites"), "|", ""))
        if (path.isNotEmpty())
            favouritePaths.add (path);

    for (auto& path : juce::StringArray::fromTokens (properties->getValue ("folders"), "|", ""))
        if (path.isNotEmpty())
            userFolders.add (juce::File (path));
}

SampleLibrary::~SampleLibrary()
{
    stopThread (2000);
}

//==============================================================================
juce::Array<juce::File> SampleLibrary::getSearchRoots() const
{
    juce::Array<juce::File> roots;

    auto exeDir = juce::File::getSpecialLocation (juce::File::currentExecutableFile)
                      .getParentDirectory();

    // Next to the plugin/app binary (and a few levels up, for plugin bundles).
    for (auto dir = exeDir; dir != juce::File(); dir = dir.getParentDirectory())
    {
        auto candidate = dir.getChildFile ("Samples");
        if (candidate.isDirectory() && ! roots.contains (candidate))
            roots.add (candidate);

        if (dir == dir.getParentDirectory())
            break;
    }

    auto documents = juce::File::getSpecialLocation (juce::File::userDocumentsDirectory)
                         .getChildFile ("MeloWaveSamples")
                         .getChildFile ("Samples");
    if (documents.isDirectory() && ! roots.contains (documents))
        roots.add (documents);

    for (auto& folder : userFolders)
        if (folder.isDirectory() && ! roots.contains (folder))
            roots.add (folder);

    return roots;
}

void SampleLibrary::addFolder (const juce::File& folder)
{
    if (! folder.isDirectory() || userFolders.contains (folder))
        return;

    userFolders.add (folder);

    juce::StringArray paths;
    for (auto& f : userFolders)
        paths.add (f.getFullPathName());

    properties->setValue ("folders", paths.joinIntoString ("|"));
    properties->saveIfNeeded();

    startScan();
}

//==============================================================================
bool SampleLibrary::isFavourite (const juce::File& file) const
{
    return favouritePaths.contains (file.getFullPathName());
}

void SampleLibrary::toggleFavourite (const juce::File& file)
{
    auto path = file.getFullPathName();

    if (favouritePaths.contains (path))
        favouritePaths.removeString (path);
    else
        favouritePaths.add (path);

    properties->setValue ("favourites", favouritePaths.joinIntoString ("|"));
    properties->saveIfNeeded();

    if (onLibraryChanged)
        onLibraryChanged();
}

//==============================================================================
juce::StringArray SampleLibrary::getCategories() const
{
    juce::StringArray categories;
    for (auto& s : samples)
        if (s.category.isNotEmpty())
            categories.addIfNotAlreadyThere (s.category);

    categories.sort (true);
    return categories;
}

juce::StringArray SampleLibrary::getKeys() const
{
    juce::StringArray keys;
    for (auto& s : samples)
        if (s.key.isNotEmpty())
            keys.addIfNotAlreadyThere (s.key);

    keys.sort (true);
    return keys;
}

//==============================================================================
void SampleLibrary::startScan()
{
    if (! isThreadRunning())
        startThread();
}

void SampleLibrary::run()
{
    juce::Array<SampleInfo> results;
    std::set<juce::String> seenPaths;

    for (auto& root : getSearchRoots())
    {
        if (threadShouldExit())
            return;

        scanRoot (root, results, seenPaths);
    }

    std::sort (results.begin(), results.end(),
               [] (const SampleInfo& a, const SampleInfo& b)
               {
                   auto byCategory = a.category.compareIgnoreCase (b.category);
                   return byCategory != 0 ? byCategory < 0
                                          : a.name.compareIgnoreCase (b.name) < 0;
               });

    juce::MessageManager::callAsync ([this, results]
    {
        samples = results;
        if (onLibraryChanged)
            onLibraryChanged();
    });
}

void SampleLibrary::scanRoot (const juce::File& root, juce::Array<SampleInfo>& results,
                              std::set<juce::String>& seenPaths)
{
    std::map<juce::String, SampleInfo> metadataByPath;
    std::map<juce::String, SampleInfo> metadataByFileName;
    loadMetadata (root, metadataByPath, metadataByFileName);

    auto files = root.findChildFiles (juce::File::findFiles, true,
                                      "*.wav;*.aif;*.aiff;*.flac;*.mp3;*.ogg");

    for (auto& file : files)
    {
        if (threadShouldExit())
            return;

        if (! seenPaths.insert (file.getFullPathName()).second)
            continue;

        SampleInfo info;
        info.file = file;
        info.name = file.getFileNameWithoutExtension();

        auto relative = file.getRelativePathFrom (root).replaceCharacter ('\\', '/');
        const SampleInfo* meta = nullptr;

        if (auto it = metadataByPath.find (relative); it != metadataByPath.end())
            meta = &it->second;
        else if (auto it = metadataByFileName.find (file.getFileName()); it != metadataByFileName.end())
            meta = &it->second;

        if (meta != nullptr)
        {
            info.name = meta->name.isNotEmpty() ? meta->name : info.name;
            info.category = meta->category;
            info.key = meta->key;
            info.bpm = meta->bpm;
            info.tags = meta->tags;
            info.durationSeconds = meta->durationSeconds;
        }

        if (info.category.isEmpty())
            info.category = guessCategory (file);

        parseNameHints (info);

        // Metadata duration avoids opening every file (matters at 40k scale).
        if (info.durationSeconds <= 0.0)
            if (auto reader = std::unique_ptr<juce::AudioFormatReader> (formatManager.createReaderFor (file)))
                if (reader->sampleRate > 0)
                    info.durationSeconds = (double) reader->lengthInSamples / reader->sampleRate;

        results.add (info);
    }
}

void SampleLibrary::loadMetadata (const juce::File& root,
                                  std::map<juce::String, SampleInfo>& byRelativePath,
                                  std::map<juce::String, SampleInfo>& byUniqueFileName)
{
    std::set<juce::String> ambiguousFileNames;

    // One metadata.json per pack folder, anywhere under the scanned root.
    for (auto& metadataFile : root.findChildFiles (juce::File::findFiles, true, "metadata.json"))
    {
        auto parsed = juce::JSON::parse (metadataFile.loadFileAsString());
        auto* array = parsed.getArray();
        if (array == nullptr)
            continue;

        auto packDir = metadataFile.getParentDirectory();
        auto packRelative = packDir == root ? juce::String()
                                            : packDir.getRelativePathFrom (root)
                                                  .replaceCharacter ('\\', '/') + "/";

        for (auto& entry : *array)
        {
            auto* obj = entry.getDynamicObject();
            if (obj == nullptr)
                continue;

            SampleInfo info;
            info.name = obj->getProperty ("name").toString();
            info.category = obj->getProperty ("category").toString();
            info.key = obj->getProperty ("key").toString();
            info.bpm = (double) obj->getProperty ("bpm");
            info.durationSeconds = (double) obj->getProperty ("duration");

            if (auto* tags = obj->getProperty ("tags").getArray())
                for (auto& tag : *tags)
                    info.tags.add (tag.toString());

            auto fileField = obj->getProperty ("file").toString().replaceCharacter ('\\', '/');
            if (fileField.isEmpty())
                continue;

            byRelativePath[packRelative + fileField] = info;

            auto fileName = juce::File (fileField).getFileName();
            if (ambiguousFileNames.count (fileName) == 0)
            {
                if (byUniqueFileName.count (fileName) > 0)
                {
                    byUniqueFileName.erase (fileName);
                    ambiguousFileNames.insert (fileName);
                }
                else
                {
                    byUniqueFileName[fileName] = info;
                }
            }
        }
    }
}

//==============================================================================
juce::String SampleLibrary::guessCategory (const juce::File& file)
{
    auto parent = file.getParentDirectory().getFileName();
    auto name = file.getFileNameWithoutExtension().toLowerCase();
    auto haystack = (parent + " " + name).toLowerCase();

    if (haystack.contains ("kick")) return "Kick";
    if (haystack.contains ("snare")) return "Snare";
    if (haystack.contains ("clap")) return "Clap";
    if (haystack.contains ("hat")) return "Hat";
    if (haystack.contains ("tom")) return "Tom";
    if (haystack.contains ("perc") || haystack.contains ("shaker")
        || haystack.contains ("conga") || haystack.contains ("tamb")) return "Percussion";
    if (haystack.contains ("bass") && haystack.contains ("loop")) return "Bass Loop";
    if (haystack.contains ("bass")) return "Bass";
    if (haystack.contains ("choir")) return "Choir Pad";
    if (haystack.contains ("voice") || haystack.contains ("vocal"))
        return haystack.contains ("chop") ? "Voice Chop" : "Voice Phrase";
    if (haystack.contains ("lead"))
        return haystack.contains ("note") ? "Lead Note" : "Lead";
    if (haystack.contains ("pluck")) return "Pluck";
    if (haystack.contains ("arp") || haystack.contains ("keys")) return "Arp & Keys";
    if (haystack.contains ("pad") || haystack.contains ("chord")) return "Pad & Chords";
    if (haystack.contains ("drum") && haystack.contains ("loop")) return "Drum Loop";
    if (haystack.contains ("loop")) return "Melodic Loop";
    if (haystack.contains ("fx") || haystack.contains ("riser")
        || haystack.contains ("impact") || haystack.contains ("sweep")) return "FX";

    return parent.isNotEmpty() ? parent : "Samples";
}

void SampleLibrary::parseNameHints (SampleInfo& info)
{
    auto name = info.file.getFileNameWithoutExtension();

    if (info.bpm <= 0.0)
    {
        // Look for a "<number>BPM" pattern, e.g. "124BPM".
        for (int i = 0; i + 3 < name.length(); ++i)
        {
            if (name.substring (i, i + 3).equalsIgnoreCase ("bpm"))
            {
                int j = i - 1;
                while (j >= 0 && juce::CharacterFunctions::isDigit (name[j]))
                    --j;

                auto bpm = name.substring (j + 1, i).getDoubleValue();
                if (bpm >= 40.0 && bpm <= 240.0)
                    info.bpm = bpm;
                break;
            }
        }
    }

    if (info.key.isEmpty())
    {
        static const char* keys[] = { "C#m", "D#m", "F#m", "G#m", "A#m",
                                      "Cm", "Dm", "Em", "Fm", "Gm", "Am", "Bm",
                                      "C#", "D#", "F#", "G#", "A#",
                                      "C", "D", "E", "F", "G", "A", "B" };

        auto tokens = juce::StringArray::fromTokens (name, "_- ", "");
        for (auto& token : tokens)
            for (auto* k : keys)
                if (token == k)
                {
                    info.key = k;
                    return;
                }
    }
}
