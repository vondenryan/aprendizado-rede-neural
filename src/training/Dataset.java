package training;

import java.util.ArrayList;
import java.util.List;

public class Dataset {
    private final List<Sample> samples = new ArrayList<>();

    public void addSample(Sample sample) {
        samples.add(sample);
    }

    public List<Sample> getSamples() {
        return samples;
    }
}
