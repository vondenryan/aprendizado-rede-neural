package training;

import nn.*;

import java.util.Arrays;

public class GradientDescentTrainer {
    private final LossFunction lossFunction = new LossFunction();

    public void train(NeuralNetwork network, Dataset dataset, int epochs, double learningRate) {
        for(int contEpochs = 0; contEpochs < epochs; contEpochs++) {
            for(Sample sample : dataset.getSamples()) {
                Matrix inputs = sample.getInputs();
                Matrix expected = sample.getExpectedOutputs();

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
                        Matrix otpt = network.forward(inputs);
                        Matrix error = otpt.subtract(expected);

                        System.out.println("\nEpoch: " + (contEpochs + 1));
                        System.out.println("Error: " + error);
                    } catch(Exception e) {
                        e.printStackTrace();
                    }
                }
            }
        }
    }

    private void calculateOutputLayerDeltas(Layer outputLayer, Matrix expected) {
        //pegando ultimo input
        Matrix output = outputLayer.getLastOutput();

        //calculando o erro
        Matrix error = output.subtract(expected);

        //calculando a derivada
        Matrix derivative = output.map(outputLayer.getActivation()::derivative);

        //calculando delta
        Matrix delta = error.hadamard(derivative);

        //atualizando o delta
        outputLayer.setDelta(delta);
    }

    private void calculateHiddenLayerDeltas(Layer current, Layer next) {
        //calculando os erros propagados
        Matrix propagated =
                next.getWeights()
                .transpose()
                .multiply(next.getDelta());

        //calculando as derivadas
        Matrix derivative =
                current.getLastOutput()
                        .map(current.getActivation()::derivative);

        //calculando o delta
        Matrix delta = propagated.hadamard(derivative);

        //atualizando o delta
        current.setDelta(delta);
    }

    private void updateWeights(Layer layer, double learningRate) {
        //calculando o gradiente
        Matrix gradients =
                layer.getDelta().multiply(layer.getLastInput().transpose());

        //calculando os novos pesos
        Matrix newWeights =
                layer.getWeights().subtract(gradients.multiply(learningRate));

        //atualizando os pesos
        layer.setWeights(newWeights);

        //calculando o novo bias
        Matrix newBias =
                layer.getBias().subtract(layer.getDelta().multiply(learningRate));

        //atualizando o bias
        layer.setBias(newBias);
    }
}
