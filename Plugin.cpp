#include <juce_audio_utils/juce_audio_utils.h>
#include <juce_dsp/juce_dsp.h>
#include <array>
#include <atomic>
#include <vector>

constexpr int N = 4096, BINS = N / 2 + 1;
using Spec = std::array<double, BINS>;

class Proc : public juce::AudioProcessor, private juce::Timer
{
public:
    juce::AudioProcessorValueTreeState params;
    std::atomic<int> learning { 0 };   // 0 = nada, 1 = referencia, 2 = minha faixa

    Proc() : AudioProcessor (BusesProperties().withInput ("In", juce::AudioChannelSet::stereo())
                                              .withOutput ("Out", juce::AudioChannelSet::stereo())),
             params (*this, nullptr, "P", layout())
    {
        ref.fill (0); mine.fill (0);
        startTimerHz (5);
    }

    static juce::AudioProcessorValueTreeState::ParameterLayout layout()
    {
        return { std::make_unique<juce::AudioParameterFloat> (juce::ParameterID { "amount", 1 }, "Intensidade", 0.0f, 1.0f, 0.75f),
                 std::make_unique<juce::AudioParameterBool> (juce::ParameterID { "voice", 1 }, "Modo voz", false) };
    }

    void prepareToPlay (double sr, int block) override
    {
        rate = sr;
        conv.prepare ({ sr, (juce::uint32) block, 2 });
        setLatencySamples (N / 2);
        rebuild();
    }
    void releaseResources() override {}

    void processBlock (juce::AudioBuffer<float>& buf, juce::MidiBuffer&) override
    {
        const int mode = learning.load();
        if (mode != 0)
        {
            const juce::SpinLock::ScopedTryLockType l (lock);
            if (l.isLocked())
                for (int i = 0; i < buf.getNumSamples(); ++i)
                {
                    fifo[(size_t) pos++] = 0.5f * (buf.getSample (0, i) + buf.getSample (buf.getNumChannels() - 1, i));
                    if (pos == N) analyse (mode == 1 ? ref : mine, mode == 1 ? refFrames : mineFrames);
                }
        }
        juce::dsp::AudioBlock<float> b (buf);
        conv.process (juce::dsp::ProcessContextReplacing<float> (b));
    }

    void learn (int mode)
    {
        {
            const juce::SpinLock::ScopedLockType l (lock);
            learning = mode; pos = 0;
            if (mode == 1) { ref.fill (0); refFrames = 0; }
            if (mode == 2) { mine.fill (0); mineFrames = 0; }
        }
        rebuild();   // durante a captura o som passa sem EQ
    }

    juce::String status() const
    {
        if (learning == 1) return "Ouvindo a REFERENCIA... (" + juce::String (refFrames.load()) + ")";
        if (learning == 2) return "Ouvindo a SUA faixa... (" + juce::String (mineFrames.load()) + ")";
        if (refFrames > 0 && mineFrames > 0) return "EQ aplicada";
        return refFrames > 0 ? "Referencia pronta. Agora capture a sua faixa." : "Capture a referencia.";
    }

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }
    const juce::String getName() const override { return "2K Master Copia"; }
    bool acceptsMidi() const override { return false; }
    bool producesMidi() const override { return false; }
    double getTailLengthSeconds() const override { return 0.1; }
    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock& dest) override
    {
        juce::MemoryOutputStream o (dest, false);
        o.writeFloat (*params.getRawParameterValue ("amount"));
        o.writeBool (*params.getRawParameterValue ("voice") > 0.5f);
        o.writeInt (refFrames); o.writeInt (mineFrames);
        o.write (ref.data(), sizeof (Spec)); o.write (mine.data(), sizeof (Spec));
    }
    void setStateInformation (const void* data, int size) override
    {
        juce::MemoryInputStream in (data, (size_t) size, false);
        if (size < (int) (2 * sizeof (Spec))) return;
        params.getParameter ("amount")->setValueNotifyingHost (in.readFloat());
        params.getParameter ("voice")->setValueNotifyingHost (in.readBool() ? 1.0f : 0.0f);
        {
            const juce::SpinLock::ScopedLockType l (lock);
            refFrames = in.readInt(); mineFrames = in.readInt();
            in.read (ref.data(), sizeof (Spec)); in.read (mine.data(), sizeof (Spec));
        }
        rebuild();
    }

private:
    void analyse (Spec& acc, std::atomic<int>& frames)
    {
        double energy = 0;
        for (float s : fifo) energy += s * s;
        if (energy / N > 1.0e-6)   // ignora silencio
        {
            work.fill (0);
            std::copy (fifo.begin(), fifo.end(), work.begin());
            window.multiplyWithWindowingTable (work.data(), N);
            fft.performFrequencyOnlyForwardTransform (work.data());
            for (int k = 0; k < BINS; ++k) acc[(size_t) k] += (double) work[(size_t) k] * work[(size_t) k];
            ++frames;
        }
        std::copy (fifo.begin() + N / 2, fifo.end(), fifo.begin());
        pos = N / 2;
    }

    static double smoothDb (const Spec& s, int frames, int k)
    {
        const int a = (int) (k * 0.89), b = juce::jmin (BINS - 1, (int) std::ceil (k * 1.12));
        double sum = 0;
        for (int i = a; i <= b; ++i) sum += s[(size_t) i];
        return 10.0 * std::log10 (sum / ((b - a + 1) * (double) frames) + 1.0e-12);
    }

    void rebuild()
    {
        const float amount = *params.getRawParameterValue ("amount");
        const bool voice = *params.getRawParameterValue ("voice") > 0.5f;
        lastAmount = amount; lastVoice = voice;
        std::vector<double> H (BINS, 1.0);

        if (learning == 0 && refFrames > 0 && mineFrames > 0)
        {
            std::vector<double> d (BINS);
            double sum = 0, weight = 0;
            for (int k = 0; k < BINS; ++k)
            {
                d[(size_t) k] = smoothDb (ref, refFrames, k) - smoothDb (mine, mineFrames, k);
                const double f = k * rate / N;
                if (f > 100 && f < 8000) { sum += d[(size_t) k] / f; weight += 1.0 / f; }
            }
            double target = 0, result = 0;
            for (int k = 0; k < BINS; ++k)
            {
                const double f = k * rate / N;
                double t = juce::jlimit (0.0, 1.0, (f - 20) / 20) * (f > 18000 ? 0.0 : 1.0);
                if (voice) t *= juce::jlimit (0.0, 1.0, (f - 50) / 40) * juce::jlimit (0.0, 1.0, (15000 - f) / 3000);
                H[(size_t) k] = std::pow (10.0, juce::jlimit (-12.0, 12.0, d[(size_t) k] - sum / weight) * t * amount / 20.0);
                target += ref[(size_t) k] / refFrames;
                result += mine[(size_t) k] / mineFrames * H[(size_t) k] * H[(size_t) k];
            }
            const double gain = std::pow (juce::jlimit (0.25, 4.0, std::sqrt (target / (result + 1.0e-12))), (double) amount);
            for (auto& h : H) h *= gain;
        }

        std::vector<double> cosine (N);
        for (int i = 0; i < N; ++i) cosine[(size_t) i] = std::cos (juce::MathConstants<double>::twoPi * i / N);
        juce::AudioBuffer<float> ir (1, N);
        for (int n = 0; n < N; ++n)
        {
            const int m = (n - N / 2 + N) % N;
            double v = H[0] + H[N / 2] * cosine[(size_t) ((m * (N / 2)) % N)];
            for (int k = 1; k < N / 2; ++k) v += 2.0 * H[(size_t) k] * cosine[(size_t) ((k * m) % N)];
            ir.setSample (0, n, (float) (v / N * (0.5 - 0.5 * cosine[(size_t) n])));
        }
        conv.loadImpulseResponse (std::move (ir), rate, juce::dsp::Convolution::Stereo::no,
                                  juce::dsp::Convolution::Trim::no, juce::dsp::Convolution::Normalise::no);
    }

    void timerCallback() override
    {
        if (lastAmount != *params.getRawParameterValue ("amount")
            || lastVoice != (*params.getRawParameterValue ("voice") > 0.5f))
            rebuild();
    }

    double rate = 44100;
    float lastAmount = 0; bool lastVoice = false;
    juce::dsp::Convolution conv;
    juce::dsp::FFT fft { 12 };
    juce::dsp::WindowingFunction<float> window { N, juce::dsp::WindowingFunction<float>::hann, false };
    std::array<float, N> fifo {};
    std::array<float, 2 * N> work {};
    Spec ref, mine;
    std::atomic<int> refFrames { 0 }, mineFrames { 0 };
    int pos = 0;
    juce::SpinLock lock;
};

class Editor : public juce::AudioProcessorEditor, private juce::Timer
{
public:
    explicit Editor (Proc& p) : AudioProcessorEditor (p), proc (p),
        amountLink (p.params, "amount", amount), voiceLink (p.params, "voice", voice)
    {
        for (juce::Component* c : { (juce::Component*) &a, (juce::Component*) &b, (juce::Component*) &stop,
                                    (juce::Component*) &voice, (juce::Component*) &amount, (juce::Component*) &info })
            addAndMakeVisible (c);
        a.onClick = [this] { proc.learn (1); };
        b.onClick = [this] { proc.learn (2); };
        stop.onClick = [this] { proc.learn (0); };
        info.setJustificationType (juce::Justification::centred);
        setSize (420, 250);
        startTimerHz (10);
    }
    void paint (juce::Graphics& g) override { g.fillAll (juce::Colour (0xff1f2838)); }
    void resized() override
    {
        auto r = getLocalBounds().reduced (16);
        for (juce::Component* c : { (juce::Component*) &a, (juce::Component*) &b, (juce::Component*) &stop,
                                    (juce::Component*) &voice, (juce::Component*) &amount, (juce::Component*) &info })
            c->setBounds (r.removeFromTop (36).reduced (0, 3));
    }
private:
    void timerCallback() override { info.setText (proc.status(), juce::dontSendNotification); }
    Proc& proc;
    juce::TextButton a { "1. Capturar referencia" }, b { "2. Capturar minha faixa" }, stop { "3. Parar e aplicar" };
    juce::ToggleButton voice { "Modo voz" };
    juce::Slider amount;
    juce::Label info;
    juce::AudioProcessorValueTreeState::SliderAttachment amountLink;
    juce::AudioProcessorValueTreeState::ButtonAttachment voiceLink;
};

juce::AudioProcessorEditor* Proc::createEditor() { return new Editor (*this); }
juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter() { return new Proc(); }
