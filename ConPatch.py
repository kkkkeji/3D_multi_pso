from torchvision import transforms
import numpy as np
import argparse
import os

from time import time

from torchvision import transforms
from PIL import *


def pytorch_switch(tensor_image):
    return tensor_image.permute(1, 2, 0)


# from patch_optimization import Attack
from patch_optimization import Attack
if __name__ == "__main__":

    load_image = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor()
    ])

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="model/yolov8s-obb.pt", help='objection detection model')
    parser.add_argument("--queries", type=int, default=100, help="the maximum number of queries allowed")
    parser.add_argument("--seeds", type=int, default=50, help=" ")
    parser.add_argument("--ratio", type=float, default=0.3, help=" ")
    parser.add_argument("--N", type=int, default=5, help="number of patch")
    parser.add_argument("--save_directory", type=str, default="./R4_A4_v8s", help="Where to store the .npy files with the results")
    parser.add_argument("--alpha", type=float, default=0.4, help="distance penalty parameter")
    parser.add_argument("--beta", type=float, default=0.6, help="repul penalty paeameter")
    parser.add_argument("--gamma", type=float, default=2.0, help="l2 penalty paeameter")
    args = parser.parse_args()

    # model = YOLO()
    # loss = MAPCalculator(model, label_format='dota', iou_threshold=0.50)
    params = {
        "model_path": args.model,
        "queries": args.queries,
        "seeds": args.seeds,
        "save_directory": args.save_directory,
        "h": 512,
        "ratio": args.ratio,
        "N": args.N,
        "alpha": args.alpha,
        "beta": args.beta,
        "gamma": args.gamma
    }

    # print(f"print model:")
    # print(model.model)
    # print("Checking model parameters...")
    # for name, param in model.model.named_parameters():
    #     print(name, param.shape)

    attack = Attack(params)
    attack.optimise()
