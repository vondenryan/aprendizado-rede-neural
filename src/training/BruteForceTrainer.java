package training;

import java.util.Arrays;

import nn.LossFunction;
import nn.Neuron;

public class BruteForceTrainer {
    public void train(Neuron neuron, double[] inputs, double expected, int epochs) {
        LossFunction lossFunction = new LossFunction();
        double learningRate = 0.01;

        for(int contEpochs = 0; contEpochs < epochs; contEpochs++) {
            //Epoch error reference
            double predicted = neuron.forward(inputs);
            double epochError = lossFunction.mse(expected, predicted);
            
            //Changing weights
            for(int cont = 0; cont < neuron.getWeights().length; cont++) {
                //getting original weight
                double weight = neuron.getWeights()[cont];

                //Incremented weight error reference
                double incrementedWeight = weight + learningRate;
                neuron.setWeight(cont, incrementedWeight);
                double incrementedPrediction = neuron.forward(inputs);
                double incrementedError = lossFunction.mse(expected, incrementedPrediction);
                
                //Decremented weight error reference
                double decrementedWeight = weight - learningRate;
                neuron.setWeight(cont, decrementedWeight);
                double decrementedPrediction = neuron.forward(inputs);
                double decrementedError = lossFunction.mse(expected, decrementedPrediction);

                //sets weight back to default
                neuron.setWeight(cont, weight);

                double bestWeight, bestWeightError;

                if(incrementedError < decrementedError) {
                    bestWeight = incrementedWeight;
                    bestWeightError = incrementedError;
                } else if(decrementedError < incrementedError) {
                    bestWeight = decrementedWeight;
                    bestWeightError = decrementedError;
                } else {
                    continue;
                }

                if(bestWeightError < epochError) {
                    neuron.setWeight(cont, bestWeight);
                    epochError = bestWeightError;
                } else {
                    neuron.setWeight(cont, weight);
                }
            }

            System.out.println("\nEpoch: " + (contEpochs + 1) + "\nError: " + epochError);
        }

        System.out.println(Arrays.toString(neuron.getWeights()));
    }
}
