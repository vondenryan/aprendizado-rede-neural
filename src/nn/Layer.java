package nn;

import java.util.Random;

public class Layer {
    private static final Random random = new Random();

    private Matrix weights;
    private Matrix bias;

    private Matrix lastInput;
    private Matrix lastWeightedSum;
    private Matrix lastOutput;
    private Matrix delta;

    private final ActivationFunction activation;

    public Layer(int neurons, int entries) {
        weights = Matrix.random(neurons, entries);
        bias = Matrix.random(neurons, 1);

        this.activation = new Sigmoid();
    }

    public Matrix forward(Matrix inputs) {
        Matrix weightedSum = weights.multiply(inputs);
        weightedSum = weightedSum.add(bias);

        Matrix output = weightedSum.map(activation::activate);

        lastInput = inputs;
        lastWeightedSum = weightedSum;
        lastOutput = output;

        return output;
    }

    public Matrix getWeights() {
        return weights;
    }

    public void setWeights(Matrix weights) {
        this.weights = weights;
    }

    public Matrix getBias() {
        return bias;
    }

    public void setBias(Matrix bias) {
        this.bias = bias;
    }

    public Matrix getLastInput() {
        return lastInput;
    }

    public void setLastInput(Matrix lastInput) {
        this.lastInput = lastInput;
    }

    public Matrix getLastWeightedSum() {
        return lastWeightedSum;
    }

    public void setLastWeightedSum(Matrix lastWeightedSum) {
        this.lastWeightedSum = lastWeightedSum;
    }

    public Matrix getLastOutput() {
        return lastOutput;
    }

    public void setLastOutput(Matrix lastOutput) {
        this.lastOutput = lastOutput;
    }

    public Matrix getDelta() {
        return delta;
    }

    public void setDelta(Matrix delta) {
        this.delta = delta;
    }

    public ActivationFunction getActivation() {
        return activation;
    }
}
