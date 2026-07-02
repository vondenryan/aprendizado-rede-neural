package training;

import nn.Layer;
import nn.LossFunction;
import nn.NeuralNetwork;
import nn.Neuron;
import nn.Dataset;

import java.util.Arrays;

public class GradientDescentTrainer {
    private final LossFunction lossFunction = new LossFunction();

    public void train(NeuralNetwork network, Dataset dataset, int epochs, double learningRate) {
        for(int contEpochs = 0; contEpochs < epochs; contEpochs++) {
            for(Sample sample : dataset.getSamples()) {
                double[] inputs = sample.getInputs();
                double[] expected = sample.getExpectedOutputs();

                network.forward(inputs);

                calculateOutputLayerDeltas(network.getLastLayer(), expected);

                for(int i = network.getLayers().size() - 2; i >= 0; i--) {
                    Layer current = network.getLayers().get(i);
                    Layer next = network.getLayers().get(i + 1);

                    calculateHiddenLayerDeltas(current, next);
                }

                for(Layer layer : network.getLayers()) {
                    updateWeights(layer, learningRate);
                }

                if((contEpochs + 1) % 100_000 == 0) {
                    try {
                        double[] otpt = network.forward(inputs);
                        double error = lossFunction.mse(expected, otpt);

                        System.out.println("\nEpoch: " + (contEpochs + 1));
                        System.out.println("Error: " + error);
                    } catch(Exception e) {
                        e.printStackTrace();
                    }
                }
            }
        }
    }

    private void calculateOutputLayerDeltas(Layer outputLayer, double[] expected) {
        for(int cont = 0; cont < outputLayer.getNeurons().length; cont++) {
            Neuron neuron = outputLayer.getNeurons()[cont];
            double output = neuron.getLastOutput();
            double target = expected[cont];

            //calculando derivadas
            double dError_dOutput = 2 * (output - target);
            double dOutput_dSum = output * (1 - output);

            //calculando delta
            double delta = dError_dOutput * dOutput_dSum;

            //salvando delta
            neuron.setDelta(delta);
        }
    }

    private void calculateHiddenLayerDeltas(Layer current, Layer next) {
        for(int cont = 0; cont < current.getNeurons().length; cont++) {
            Neuron neuron = current.getNeurons()[cont];
            double propagatedError = 0;

            //calculando o erro propagado
            for(int nextCont = 0; nextCont < next.getNeurons().length; nextCont++) {
                Neuron nextNeuron = next.getNeurons()[nextCont];

                propagatedError += nextNeuron.getWeights()[cont] * nextNeuron.getDelta();
            }

            //calculando o delta
            double delta = propagatedError * neuron.getLastOutput() * (1 - neuron.getLastOutput());

            //salvando o delta
            neuron.setDelta(delta);
        }
    }

    private void updateWeights(Layer layer, double learningRate) {
        for(int i = 0; i < layer.getNeurons().length; i++) {
            Neuron neuron = layer.getNeurons()[i];

            //atualizando o bias
            neuron.setBias(neuron.getBias() - learningRate * neuron.getDelta());

            //percorrendo todos os pesos
            for(int j = 0; j < neuron.getWeights().length; j++) {
                //pegando o input especifico do peso
                double input = neuron.getLastInputs()[j];

                //calculando o gradiente
                double gradient = neuron.getDelta() * input;

                //calculando o novo peso
                double newWeight = neuron.getWeights()[j] - learningRate * gradient;

                //definindo o novo peso
                neuron.setWeight(j, newWeight);
            }
        }
    }
}
