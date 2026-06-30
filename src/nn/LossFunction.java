package nn;

public class LossFunction {
    public double mse(double expected, double predicted) {
        double error = Math.pow((expected - predicted), 2);
        
        return error;
    }

    public double mse(double[] expected, double[] predicted) throws Exception {
        if(expected.length == predicted.length) {
            double errorMedium = 0;
            for(int cont = 0; cont < expected.length; cont++) {
                errorMedium += Math.pow((expected[cont] - predicted[cont]), 2);
            }

            return errorMedium / expected.length;
        } else {
            throw new Exception("Expected and predicted arrays sizes differs");
        }
    }
}
