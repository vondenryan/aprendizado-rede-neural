package nn;

public class Neuron {
    private final ActivationFunction activation = new Sigmoid();

    private double[] weights;
    private double bias;

    private double[] lastInputs;
    private double lastOutput;
    private double lastWeightedSum;
    private double delta;
    
    public Neuron(double[] weights, double bias) {
        this.weights = weights;
        this.bias = bias;
    }

    public double forward(double[] inputs) {
        double sum = bias;

        for(int cont = 0; cont < inputs.length; cont++) {
            sum += weights[cont] * inputs[cont];
        }

        double output = activation.activate(sum);

        lastInputs = inputs.clone();
        lastOutput = output;
        lastWeightedSum = sum;

        return output;
    }

    public double[] getWeights() {
        return weights;
    }

    public void setWeight(int index, double value) {
        this.weights[index] = value;
    }

    public double getBias() {
        return bias;
    }

    public void setBias(double bias) {
        this.bias = bias;
    }

    public void setWeights(double[] weights) {
        this.weights = weights;
    }

    public double[] getLastInputs() {
        return lastInputs;
    }

    public void setLastInputs(double[] lastInputs) {
        this.lastInputs = lastInputs;
    }

    public double getLastOutput() {
        return lastOutput;
    }

    public void setLastOutput(double lastOutput) {
        this.lastOutput = lastOutput;
    }

    public double getLastWeightedSum() {
        return lastWeightedSum;
    }

    public void setLastWeightedSum(double lastWeightedSum) {
        this.lastWeightedSum = lastWeightedSum;
    }

    public double getDelta() {
        return delta;
    }

    public void setDelta(double delta) {
        this.delta = delta;
    }
}
