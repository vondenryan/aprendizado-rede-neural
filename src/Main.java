import java.util.Arrays;
import java.util.Random;

import nn.*;
import training.BruteForceTrainer;
import training.Dataset;
import training.GradientDescentTrainer;
import training.Sample;

public class Main {
    public static void main(String[] args) throws Exception {
//        BruteForceTrainer bruteForceTrainer = new BruteForceTrainer();
//        GradientDescentTrainer gradientTrainer = new GradientDescentTrainer();
//
        NeuralNetwork network = new NeuralNetwork();
        network.addLayer(new Layer(2, 2)); //hidden layer
        network.addLayer(new Layer(1, 2)); //output layer
//
//        Dataset xorDataset = new Dataset();
//        xorDataset.addSample(new Sample(new double[]{0, 0}, new double[]{0}));
//        xorDataset.addSample(new Sample(new double[]{0, 1}, new double[]{1}));
//        xorDataset.addSample(new Sample(new double[]{1, 0}, new double[]{1}));
//        xorDataset.addSample(new Sample(new double[]{1, 1}, new double[]{0}));
//
//        Dataset orDataset = new Dataset();
//        orDataset.addSample(new Sample(new double[]{0, 0}, new double[]{0}));
//        orDataset.addSample(new Sample(new double[]{0, 1}, new double[]{1}));
//        orDataset.addSample(new Sample(new double[]{1, 0}, new double[]{1}));
//        orDataset.addSample(new Sample(new double[]{1, 1}, new double[]{1}));
//
//        gradientTrainer.train(network, orDataset, 500_000, 0.01);
//
        Matrix inputs = new Matrix(new double[][]{
                {0},
                {1}
        });

        Matrix test = network.forward(inputs);

        System.out.println(test);
    }
}
