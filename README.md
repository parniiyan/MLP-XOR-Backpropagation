# MLP XOR - Backpropagation

A simple implementation of a Multi-Layer Perceptron (MLP) neural network from scratch using Python to solve the XOR problem.

## Project Overview

This project implements a neural network trained with the Backpropagation algorithm. The network learns the bipolar XOR logic function using a Bipolar Sigmoid activation function.

The implementation uses Python lists and mathematical operations without relying on machine learning frameworks such as TensorFlow or PyTorch.

## Network Architecture

- Input layer: 2 neurons
- Hidden layer: 2 neurons
- Output layer: 1 neuron
- Bias: One bias for each hidden neuron and the output neuron
- Activation function: Bipolar Sigmoid
- Learning algorithm: Backpropagation

## Dataset

The network is trained using the following bipolar XOR patterns:

| Input 1 | Input 2 | Target |
| ------- | ------- | ------ |
| +1      | +1      | -1     |
| +1      | -1      | +1     |
| -1      | +1      | +1     |
| -1      | -1      | -1     |

## Experiments

The network is evaluated using different learning rates and training epochs.

**Learning rates:**

- 0.05
- 0.25
- 0.5

**Training epochs:**

- 1,000
- 10,000
- 25,000

All experiments start with the same initial weights to make the comparison more consistent.

## Results

The following table shows the final Mean Squared Error (MSE) for each experiment.

| Learning Rate | Epochs | Final MSE |
| ------------- | -----: | --------: |
| 0.05          |  1,000 |  0.999406 |
| 0.05          | 10,000 |  0.001106 |
| 0.05          | 25,000 |  0.000363 |
| 0.25          |  1,000 |  1.000004 |
| 0.25          | 10,000 |  1.000004 |
| 0.25          | 25,000 |  1.000004 |
| 0.5           |  1,000 |  1.000055 |
| 0.5           | 10,000 |  1.000055 |
| 0.5           | 25,000 |  1.000055 |

The best result in these experiments was achieved with a learning rate of **0.05** and **25,000 epochs**.

## Learning Curves

The training process is visualized using MSE plots. Nine plots are generated, one for each combination of learning rate and training epochs.

The plots are saved in the `results/` directory.

## Requirements

- Python 3
- Matplotlib

## How to Run

1. Clone the repository:

   ```bash
   git clone https://github.com/YOUR-USERNAME/MLP-XOR-Backpropagation.git
   ```

2. Navigate to the project directory:

   ```bash
   cd MLP-XOR-Backpropagation
   ```

3. Install the required library:

   ```bash
   pip install -r requirements.txt
   ```

4. Run the program:

   ```bash
   python main.py
   ```

## Project Structure

```text
MLP-XOR-Backpropagation/
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
├── results/
│   └── Learning_Alpha_*.png
└── report/
    └── Project-Report.pdf
```

## Technologies

- Python
- Matplotlib
- Backpropagation
- Multi-Layer Perceptron (MLP)

## Author

Computer Engineering Student
