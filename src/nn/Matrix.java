package nn;

import java.util.Random;
import java.util.function.Function;

public class Matrix {
    private static final Random random = new Random();
    private final double[][] values;

    public Matrix(int rows, int cols) {
        values = new double[rows][cols];
    }

    public Matrix(double[][] values) {
        this.values = values;
    }
    
    @Override
    public String toString() {
        StringBuilder matrixString = new StringBuilder();

        for(double[] i : values) {
            for(double v : i) {
                matrixString.append(v).append(" ");
            }
            matrixString.append("\n");
        }

        return matrixString.toString();
    }

    // --===[ Utilitarias ]===--

    public static Matrix random(int rows, int cols) {
        Matrix result = new Matrix(rows, cols);

        for(int i = 0; i < rows; i++) {
            for(int j = 0; j < cols; j++) {
                result.set(i, j, random.nextDouble() * 2 - 1);
            }
        }

        return result;
    }

    public static Matrix zeros(int rows, int cols) {
        Matrix result = new Matrix(rows, cols);

        for(int i = 0; i < rows; i++) {
            for(int j = 0; j < cols; j++) {
                result.set(i, j, 0);
            }
        }

        return result;
    }

    public static Matrix ones(int rows, int cols) {
        Matrix result = new Matrix(rows, cols);

        for(int i = 0; i < rows; i++) {
            for(int j = 0; j < cols; j++) {
                result.set(i, j, 1);
            }
        }

        return result;
    }

    public static Matrix identity(int size) {
        Matrix result = new Matrix(size, size);

        for(int i = 0; i < size; i++) {
            result.set(i, i, 1);
        }

        return result;
    }

    public static Matrix column(double...valuesArr) {
        Matrix result = new Matrix(valuesArr.length, 1);

        for(int i = 0; i < valuesArr.length; i++) {
            result.set(i, 0, valuesArr[i]);
        }

        return result;
    }

    public static Matrix row(double...valuesArr) {
        Matrix result = new Matrix(1, valuesArr.length);

        for(int i = 0; i < valuesArr.length; i++) {
            result.set(0, i, valuesArr[i]);
        }

        return result;
    }

    public Matrix copy() {
        return new Matrix(values);
    }

    // --===[ Operações matemáticas ]===--

    public Matrix add(Matrix other) throws IllegalArgumentException {
        if(getRows() != other.getRows() || getCols() != other.getCols()) {
            throw new IllegalArgumentException("Matrices must have the same dimensions.");
        }

        Matrix result = new Matrix(getRows(), getCols());

        for(int rows = 0; rows < getRows(); rows++) {
            for(int cols = 0; cols < getCols(); cols++) {
                double value = get(rows, cols) + other.get(rows, cols);
                result.set(rows, cols, value);
            }
        }

        return result;
    }

    public Matrix subtract(Matrix other) throws IllegalArgumentException {
        if(getRows() != other.getRows() || getCols() != other.getCols()) {
            throw new IllegalArgumentException("Matrices must have the same dimensions.");
        }

        Matrix result = new Matrix(getRows(), getCols());

        for(int rows = 0; rows < getRows(); rows++) {
            for(int cols = 0; cols < getCols(); cols++) {
                double value = get(rows, cols) - other.get(rows, cols);
                result.set(rows, cols, value);
            }
        }

        return result;
    }

    public Matrix multiply(double scalar) {
        Matrix result = new Matrix(getRows(), getCols());

        for(int i = 0; i < getRows(); i++) {
            for(int j = 0; j < getCols(); j++) {
                result.set(i, j, get(i, j) * scalar);
            }
        }

        return result;
    }

    public Matrix multiply(Matrix other) throws IllegalArgumentException {
        if(getCols() != other.getRows()) {
            throw new IllegalArgumentException("Matrix A column size must equals matrix B line size.");
        }

        Matrix result = new Matrix(getRows(), other.getCols());

        for(int i = 0; i < getRows(); i++) {
            for(int j = 0; j < other.getCols(); j++) {
                result.set(i, j, 0);

                for(int k = 0; k < getCols(); k++) {
                    result.set(i, j, result.get(i, j) + (get(i, k) * other.get(k, j)));
                }
            }
        }

        return result;
    }

    public Matrix hadamard(Matrix other) throws IllegalArgumentException {
        if(getRows() != other.getRows() || getCols() != other.getCols()) {
            throw new IllegalArgumentException("Matrices must have the same dimensions.");
        }

        Matrix result = new Matrix(getRows(), getCols());

        for(int i = 0; i < getRows(); i++) {
            for(int j = 0; j < getCols(); j++) {
                result.set(i, j, get(i, j) * other.get(i, j));
            }
        }

        return result;
    }

    public Matrix transpose() {
        Matrix result = new Matrix(getCols(), getRows());

        for(int i = 0; i < getRows(); i++) {
            for(int j = 0; j < getCols(); j++) {
                result.set(j, i, get(i, j));
            }
        }

        return result;
    }

    public Matrix map(Function<Double, Double> function) {
        Matrix result = new Matrix(getRows(), getCols());

        for(int i = 0; i < getRows(); i++) {
            for(int j = 0; j < getCols(); j++) {
                result.set(i, j, function.apply(get(i, j)));
            }
        }

        return result;
    }

    // --===[ Métodos Get & Set ]===--

    public int getRows() {
        return  values.length;
    }

    public int getCols() {
        return  values[0].length;
    }

    public double get(int row, int col) {
        return  values[row][col];
    }

    public void set(int row, int col, double value) {
        values[row][col] = value;
    }
}
