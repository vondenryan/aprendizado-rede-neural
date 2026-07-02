package nn;

public class Sigmoid implements ActivationFunction {
    public double activate(double x) {
        return 1.0 / (1.0 + Math.exp(-x));
    }

    public double derivative(double output) {
        return output * (1 - output);
    };
}
