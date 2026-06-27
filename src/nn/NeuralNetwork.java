package nn;

import java.util.ArrayList;
import java.util.List;

public class NeuralNetwork {
    private final List<Layer> layers = new ArrayList<>();

    public double[] forward(double[] inputs) {
        double[] current = inputs;

        for(Layer layer : layers) {
            current = layer.forward(current);
        }

        return current;
    }

    public void addLayer(Layer layer) {
        layers.add(layer);
    }

    public List<Layer> getLayers() {
        return layers;
    }

    public Layer getLastLayer() {
        return layers.getLast();
    }
}
