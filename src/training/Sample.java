package training;

import nn.Matrix;

public class Sample {
    private Matrix inputs;
    private Matrix expectedOutputs;

    public Sample(Matrix inputs, Matrix expectedOutputs) {
        this.inputs = inputs;
        this.expectedOutputs = expectedOutputs;
    }

    public Matrix getInputs() {
        return inputs;
    }

    public void setInputs(Matrix inputs) {
        this.inputs = inputs;
    }

    public Matrix getExpectedOutputs() {
        return expectedOutputs;
    }

    public void setExpectedOutputs(Matrix expectedOutputs) {
        this.expectedOutputs = expectedOutputs;
    }
}
