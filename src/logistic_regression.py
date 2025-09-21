import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math
import logging
import pydantic
import matplotlib.pyplot as plt
from pydantic import BaseModel,conint
import logfire
import time

torch.manual_seed(0)
logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)
file_handler = logging.FileHandler("log.txt", mode="a", encoding="utf-8")
logger.addHandler(file_handler)


class ToyDatasetGenerator(BaseModel):
    def __init__(self):
        super().__init__()
        self.data_size: conint(multiple_of=2)

    def generate(data_size: int):
        predictors = torch.randn(
            [data_size, 2],
            requires_grad=True
        )  # if datasize is not pair, there's a dimension mismatch
        logger.info(f"Criterion mean is : {torch.mean(predictors)}")
        linear_transformation=nn.Linear(in_features=2,out_features=1)
        target = linear_transformation(predictors)
        target=target.detach()
        logger.info(f'Here is the shape of the target after linear transformation:{target.shape}')

        #target = predictors[:,0] * 2 + predictors[:,1] * 3 + 1
        noise = torch.randn_like(target) * 0.1

        target = torch.bernoulli(torch.sigmoid(target + noise))

        return predictors, target


class LogisticRegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_1 = nn.Linear(in_features=2, out_features=1)

    def forward(self, x):
        print()
        logits=self.layer_1(x)
        return logits


if __name__ == "__main__":
    logistic_regression_model = LogisticRegressionModel()
    optimizer = optim.SGD(logistic_regression_model.parameters(), lr=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    predictors, target = ToyDatasetGenerator.generate(1000)
    assert predictors.shape[0] == target.shape[0]
    print(f'Predictor first dim {predictors[0]}')
    #assert predictors[0]==target[0]
    logits = logistic_regression_model(predictors)
    logger.info(f"Logits shape : {logits.shape} | Predictors shape : {predictors.shape}")

    EPOCH = 1000
    loss_progression=[]
    epoch_index=[]

    for i in range(EPOCH):
        optimizer.zero_grad()
        logits = logistic_regression_model(predictors)
        loss = loss_fn(logits, target)
        loss.backward(retain_graph=True)
        optimizer.step()
        logits = logistic_regression_model(predictors)
        if i % 10 == 0:
            loss_progression.append(loss.item())
            epoch_index.append(i)

    logger.info(f"Loss: {loss.item():4f}")
    plt.scatter(loss_progression,epoch_index)