import java.util.Arrays;

import nn.Layer;
import nn.LossFunction;
import nn.NeuralNetwork;
import nn.Neuron;
import training.BruteForceTrainer;
import training.GradientDescentTrainer;

public class Main {
    public static void main(String[] args) throws Exception {
        BruteForceTrainer bruteForceTrainer = new BruteForceTrainer();
        GradientDescentTrainer gradientTrainer = new GradientDescentTrainer();

        Neuron n1 = new Neuron(new double[]{0.5, -0.2}, 0.1);
        Neuron n2 = new Neuron(new double[]{0.3, 0.8}, 0.1);
        Neuron n3 = new Neuron(new double[]{0.7, -0.1}, 0.1);

        NeuralNetwork network = new NeuralNetwork();
    }
}
