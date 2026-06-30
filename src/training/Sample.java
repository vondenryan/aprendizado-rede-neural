package training;

public class Sample {
    private double[] inputs;
    private double[] expectedOutputs;

    public Sample(double[] inputs, double[] expectedOutputs) {
        this.inputs = inputs;
        this.expectedOutputs = expectedOutputs;
    }

    public double[] getInputs() {
        return inputs;
    }

    public void setInputs(double[] inputs) {
        this.inputs = inputs;
    }

    public double[] getExpectedOutputs() {
        return expectedOutputs;
    }

    public void setExpectedOutputs(double[] expectedOutputs) {
        this.expectedOutputs = expectedOutputs;
    }
}
