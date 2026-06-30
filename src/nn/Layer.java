package nn;

import java.util.Random;

public class Layer {
    private static final Random random = new Random();
    private Neuron[] neurons;

    public Layer(int neuronsCount, int entriesCount) {
        //declaring the neurons storage vector
        this.neurons = new Neuron[neuronsCount];

        //initializing each neuron
        for(int i = 0; i < neuronsCount; i++) {
            //declaring weights vector
            double[] weights = new double[entriesCount];

            //initializng the weights
            for(int j = 0; j < entriesCount; j++) {
                //initializing weights with random values between -1 and 1
                weights[j] = random.nextDouble() * 2 - 1;
            }

            //initializing neuron  bias
            double bias = random.nextDouble() * 2 - 1;

            neurons[i] = new Neuron(weights, bias);
        }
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
