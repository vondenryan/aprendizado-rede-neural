package nn;

public class Layer {
    private Neuron[] neurons;

    public Layer(Neuron[] neurons) {
        this.neurons = neurons;
    }

    public double[] forward(double[] inputs) {
        double[] outputs = new double[neurons.length];

        for(int cont = 0; cont < neurons.length; cont++)  {
            outputs[cont] = neurons[cont].forward(inputs);
        }

        return outputs;
    }

    public Neuron[] getNeurons() {
        return neurons;
    }

    public void setNeurons(Neuron[] neurons) {
        this.neurons = neurons;
    }
}
