import nn.*;
import training.Dataset;
import training.GradientDescentTrainer;
import training.Sample;

public class Main {
    public static void main(String[] args) throws Exception {
        GradientDescentTrainer gradientTrainer = new GradientDescentTrainer();

        NeuralNetwork network = new NeuralNetwork();
        network.addLayer(new Layer(2, 2)); //hidden layer
        network.addLayer(new Layer(1, 2)); //output layer
        
        Matrix inputs = Matrix.column(0, 1);

        Dataset xorDataset = new Dataset();
        xorDataset.addSample(new Sample(
                Matrix.column(0, 0),
                Matrix.column(0)
        ));
        
        xorDataset.addSample(new Sample(
                Matrix.column(0, 1),
                Matrix.column(1)
        ));

        xorDataset.addSample(new Sample(
                Matrix.column(1, 0),
                Matrix.column(1)
        ));

        xorDataset.addSample(new Sample(
                Matrix.column(1, 1),
                Matrix.column(0)
        ));

        gradientTrainer.train(network, xorDataset, 1_000_000, 0.01);

        Matrix test = network.forward(inputs);

        System.out.println(test);
    }
}
