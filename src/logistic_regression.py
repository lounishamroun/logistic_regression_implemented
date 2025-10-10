import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import math
import logging
import pydantic
import matplotlib.pyplot as plt
from pydantic import BaseModel,conint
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

    @staticmethod 
    def generate(data_size: int):
        predictors = torch.randn(
            [data_size, 2],
            dtype=torch.float32
        )  # if datasize isn't odd , there's a dimension mismatch
        logger.info(f"Criterion mean is : {torch.mean(predictors)}")
        linear_transformation=nn.Linear(in_features=2,out_features=1)
        target = linear_transformation(predictors)
        target=target.detach()
        logger.info(f'Here is the shape of the target after linear transformation:{target.shape}')
        target = predictors[:,0] * 2 + predictors[:,1] * 3 + 1
        noise = torch.randn_like(target) * 0.1
        target = torch.bernoulli(torch.sigmoid(target + noise))

        return predictors, target.unsqueeze(1)


class LogisticRegressionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_1 = nn.Linear(in_features=2, out_features=1)

    def forward(self, x):
        print()
        logits=self.layer_1(x)
        return logits


if __name__ == "__main__":

    DATA_SIZE=1000
    EPOCH = 3000
    loss_progression=[]
    epoch_index=[]
    good_catch=0


    logistic_regression_model = LogisticRegressionModel()
    adam_optimizer = optim.AdamW(logistic_regression_model.parameters(), lr=0.01)
    loss_fn = nn.BCEWithLogitsLoss()
    predictors, target = ToyDatasetGenerator.generate(DATA_SIZE)
    predictors_train,target_train = predictors[0:int(DATA_SIZE*0.8)],target[int(DATA_SIZE*0.8):0]
    print(f'Training predictors shape : {predictors_train.shape} | Training target shape :  {target_train.shape}')
    predictors_test,target_test = predictors[int(DATA_SIZE*0.2):DATA_SIZE],target[int(DATA_SIZE*0.2):DATA_SIZE]
    print(f'Testing predictors shape : {predictors_test.shape} | Testing target shape :  {target_test.shape}')
    assert predictors.shape[0] == target.shape[0]

    for i in range(EPOCH):
        logistic_regression_model.train()
        adam_optimizer.zero_grad()
        logits_train = logistic_regression_model(predictors_train)
        loss = loss_fn(logits_train, target_train)
        
        if i % 10 == 0:
            loss_progression.append(loss.item())
            epoch_index.append(i)

        loss.backward()
        adam_optimizer.step()
       
    logistic_regression_model.eval()
    torch.no_grad()
    logits_test = logistic_regression_model(predictors_test)
    
    for logit_index,logit in enumerate(logits_test):
        if torch.round(torch.sigmoid(logit))==target_test[logit_index].item():
            good_catch += 1



    logger.info(f"Accuracy: {(good_catch/len(target_test))*100}%")
    logger.info(f"Good catch {good_catch/len(target_test)}")
    logger.info(f"Loss: {loss.item():4f}")
    plt.plot(epoch_index, loss_progression)