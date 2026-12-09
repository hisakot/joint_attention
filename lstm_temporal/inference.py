import argparse
import glob
import json
import os
import time

import cv2
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from torch.utils.tensorboard import SummaryWriter

import config
import dataset
import train
import PJAE_conv
import transGan
import swin_unet

def test(test_dataloader, model, loss_function, device, yaw):
    model.eval()
    total_loss = 0

    with torch.no_grad():
        with tqdm(total=len(test_dataloader)) as pbar:
            for i, data in enumerate(test_dataloader):
                inputs = data[0].to(device)
                '''
                for key, val in inp.items():
                    if torch.is_tensor(val):
                        inp[key] = val.to(device)
                '''

                targets = data[1].to(device)

                if inputs is None or targets is None:
                    continue

                pred = model(inputs)

                if loss_function == "cos_similarity":
                    pred_1vec = pred.view(pred.size(0), -1)
                    targets_1vec = targets.view(targets.size(0), -1)
                    cos_loss = F.cosine_similarity(pred_1vec, targets_1vec)
                    loss = (1 - cos_loss).mean()
                elif loss_function == "MSE":
                    loss = nn.MSELoss(pred, targets)
                elif loss_function == "MAE":
                    lossfunc = nn.L1Loss()
                    loss = lossfunc(pred, targets)

                pred = pred.to("cpu").detach().numpy().copy()
                pred = np.squeeze(pred, 0)
                pred = np.transpose(pred, (1, 2, 0))
                pred *= 255.
                pred = pred.astype(np.uint8)
                pred = cv2.resize(pred, (640, 320))
                # rotation (reverse)
                # rotation of saved image is reset to run eval_result.py
                map_x, map_y = dataset.rotate_omni_img(320, 640, 0, 0, -yaw)
                pred = cv2.remap(pred, map_x.astype(np.float32), map_y.astype(np.float32),
                                 interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)

                # pred = cv2.applyColorMap(pred, cv2.COLORMAP_JET)
                cv2.imwrite("data/pred/result_hm/" + str(i).zfill(6) + ".png", pred)
                pbar.update()

def main():

    parser = argparse.ArgumentParser(description="Process some integers")
    parser.add_argument("--model", required=True, help="Write model path")
    parser.add_argument("--yaw", required=True, help="Write rotation degree of yaw")
    args = parser.parse_args()

    cfg = config.Config()
    img_height = cfg.img_height
    img_width = cfg.img_width
    in_ch = cfg.in_ch
    seq_len = cfg.seq_len
    test_data_dir = cfg.test_data_dir

    '''
    model = PJAE_conv.ModelSpatial(in_ch=5)
    model = transGan.TransGAN_LSTM(patch_size=10, emb_size=512, num_heads=2, forward_expansion=4,
                                   img_height=img_height, img_width=img_width, in_ch=5, seq_len=seq_len)
    '''
    model = swin_unet.SwinUnet(img_height=img_height, img_width=img_width,
                               patch_size=2, in_chans=in_ch, num_classes=1, embed_dim=48,
                               lstm_input_dim=384, lstm_hidden_dim=384, seq_len=seq_len)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.device_count() > 0:
        print("---------- Use GPU ----------")
    else:
        print("---------- Use CPU ----------")
    model.to(device)

    # loss_function = "MSE"
    # loss_function = "MAE"
    loss_function = "cos_similarity"

    checkpoint = torch.load(args.model)
    if torch.cuda.device_count() >= 1:
        model.load_state_dict(checkpoint["net_state_dict"], strict=False)
    else:
        from collections import OrderedDict
        state_dict = OrderedDict()
        for k, v in checkpoint["net_state_dict"].items():
            name = k[7:] # remove "module."
            state_dict[name] = v
        model.load_state_dict(state_dict)
    model.eval()

    test_data = dataset.Dataset(test_data_dir,
                                img_height=img_height, img_width=img_width, ch=in_ch,
                                seq_len=seq_len, transform=None, is_train=False,
                                inf_rotate=int(args.yaw))
    test_dataloader = DataLoader(test_data, batch_size=1,
                                 shuffle=False, num_workers=1)
    test(test_dataloader, model, loss_function, device, int(args.yaw))

if __name__ == "__main__":
    main()
