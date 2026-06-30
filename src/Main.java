import java.util.Arrays;
import java.util.Random;

import nn.Layer;
import nn.LossFunction;
import nn.NeuralNetwork;
import nn.Neuron;
import training.BruteForceTrainer;
import training.Dataset;
import training.GradientDescentTrainer;
import training.Sample;

public class Main {
    public static void main(String[] args) throws Exception {
        BruteForceTrainer bruteForceTrainer = new BruteForceTrainer();
        GradientDescentTrainer gradientTrainer = new GradientDescentTrainer();

        NeuralNetwork network = new NeuralNetwork();
        network.addLayer(new Layer(100, 100)); //hidden layer
        network.addLayer(new Layer(100, 100)); //hidden layer
        network.addLayer(new Layer(100, 100)); //hidden layer
        network.addLayer(new Layer(100, 100)); //hidden layer
        network.addLayer(new Layer(2, 100)); //output layer

        Dataset dataset = new Dataset();

        gradientTrainer.train(network, dataset, 500_000, 0.01);
    }
}
