import random as r
import math
from matplotlib import pyplot as plt
import os

# activation function
def sigmoid(x):
    res = (2 / (1 + math.exp(-x))) - 1
    return res


def derivativeSigmoid(f):
    return 0.5 * (1 - f) * (1 + f)


def feedForward(inputs, targets, w, v, alpha):
    outputs = []
    for i in range(len(inputs)):
        sigmoidZ = [1]
        for j in range(len(w)):
            sigma = 0

            # zin
            for k in range(len(inputs[i])):
                sigma += w[j][k] * inputs[i][k]

            # activation on z
            sigmoidZ.append(sigmoid(sigma))

        # yin
        sigma = 0
        for k in range(len(sigmoidZ)):
            sigma += v[k] * sigmoidZ[k]

        # activation on y
        y = sigmoid(sigma)
        outputs.append(y)
        checkError(y, targets[i], w, v, sigmoidZ, inputs[i], alpha)
    return v, w, outputs


def backPropagation(y, t, v, sigmoidZ):
    deltaFinal = (t - y) * derivativeSigmoid(y)

    delta = [deltaFinal]
    for i in range(1, len(v)):
        deltaIn = deltaFinal * v[i]
        tmp = deltaIn * derivativeSigmoid(sigmoidZ[i])
        delta.append(tmp)
    return delta


def setWeights(delta, sigmoidZ, w, v, inputs, alpha):
    diffV, diffW = weightDifference(delta, sigmoidZ, inputs, alpha)
    for i in range(len(v)):
        v[i] += diffV[i]

    for i in range(len(w)):
        for j in range(len(w[i])):
            w[i][j] += diffW[i][j]

    return v, w


def weightDifference(delta, sigmoidZ, inputs, alpha):
    diffV = []
    diffW = []

    for j in range(len(sigmoidZ)):
        if j == 0:
            z = 1
        else:
            z = sigmoidZ[j]

        diffV.append(alpha * delta[0] * z)

    for i in range(1, len(delta)):
        tmp = []
        for j in range(len(inputs)):
            tmp.append(alpha * delta[i] * inputs[j])
        diffW.append(tmp)

    return diffV, diffW


def checkError(y, t, w, v, sigmoidZ, inputs, alpha):
    delta = backPropagation(y, t, v, sigmoidZ)
    setWeights(delta, sigmoidZ, w, v, inputs, alpha)


def predict(inputs, w, v):
    outputs = []

    for x in inputs:
        sigmoidZ = [1]

        for j in range(len(w)):
            sigma = 0
            for k in range(len(x)):
                sigma += w[j][k] * x[k]

            sigmoidZ.append(sigmoid(sigma))

        sigma = 0
        for k in range(len(sigmoidZ)):
            sigma += v[k] * sigmoidZ[k]

        y = sigmoid(sigma)
        outputs.append(y)

    return outputs


def calculateMSE(targets, outputs):
    error = 0

    for i in range(len(targets)):
        error += (targets[i] - outputs[i]) ** 2

    return error / len(targets)


inputs = [[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1]]
targets = [-1, 1, 1, -1] # inputs XOR

# first layer
w = [[r.uniform(-0.5, 0.5) for _ in range(3)] for _ in range(2)]

# second layer
v = [r.uniform(-0.5, 0.5) for _ in range(3)]

startW = [row.copy() for row in w]
startV = v.copy()

alphas = [0.05, 0.25, 0.5]
epochs = [1000, 10000, 25000]

for alpha in alphas:
    for epoch in epochs:
        # Reset weights for each experiment
        w_copy = [row.copy() for row in startW]
        v_copy = startV.copy()

        mse_history = []
        epoch_history = []

        # Training
        for i in range(epoch):
            v_copy, w_copy, outputs = feedForward(
                inputs, targets, w_copy, v_copy, alpha
            )

            # Calculate MSE every 1% of training
            interval = max(1, epoch // 100)

            if (i + 1) % interval == 0:
                current_outputs = predict(inputs, w_copy, v_copy)
                mse = calculateMSE(targets, current_outputs)

                mse_history.append(mse)
                epoch_history.append(i + 1)

        # Final predictions after training
        netAnswer = predict(inputs, w_copy, v_copy)
        finalMSE = calculateMSE(targets, netAnswer)

        # Print results
        print("\n" + "=" * 80)
        print("Alpha:", alpha)
        print("Epoch:", epoch)

        print("Start W:", startW)
        print("Final W:", w_copy)

        print("Start V:", startV)
        print("Final V:", v_copy)

        print("\nNetwork Answers:")

        for x, target, output in zip(inputs, targets, netAnswer):
            print(
                f"Input: {x} | "
                f"Target: {target} | "
                f"Output: {output:.6f}"
            )

        print("Final MSE:", finalMSE)
        print("=" * 80)

        # Plot learning progress
        plt.figure(figsize=(8, 5))
        plt.plot(epoch_history, mse_history)
        plt.title(f"Learning Progress - Alpha={alpha}, Epoch={epoch}")
        plt.xlabel("Epoch")
        plt.ylabel("MSE")
        plt.grid(True)

        script_dir = os.path.dirname(os.path.abspath(__file__))
        filename = f"Learning_Alpha_{alpha}_Epoch_{epoch}.png"
        filepath = os.path.join(script_dir, filename)

        plt.savefig(filepath, dpi=300, bbox_inches="tight")
        plt.close()