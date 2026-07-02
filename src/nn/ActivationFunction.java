package nn;

public interface ActivationFunction {
    double activate(double input);
    double derivative(double output);
}
