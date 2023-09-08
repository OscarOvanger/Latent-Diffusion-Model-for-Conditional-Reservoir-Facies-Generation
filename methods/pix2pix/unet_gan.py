"""
Implementation of the model from "U-net generative adversarial network for subsurface facies modeling"
GAN implementation from [https://github.com/eriklindernoren/PyTorch-GAN/blob/master/implementations/cgan/cgan.py]
"""

import argparse
import os
import numpy as np
import math
import itertools
import time
import datetime
import sys

import wandb
from einops import repeat, rearrange

import torch.nn as nn
import torch.nn.functional as F
import torch
import torchvision.transforms as transforms
from torchvision.utils import save_image
from torch.utils.data import DataLoader
from torchvision import datasets
from torch.autograd import Variable

from methods.pix2pix.models import *
from preprocessing.preprocess import DatasetImporter, GeoDataset
from utils import get_root_dir


parser = argparse.ArgumentParser()
parser.add_argument("--n_categories", type=int, default=4, help="number of facies types.")
parser.add_argument("--epoch", type=int, default=0, help="epoch to start training from")
parser.add_argument("--n_epochs", type=int, default=200, help="number of epochs of training")
parser.add_argument("--dataset_name", type=str, default="facies", help="name of the dataset")
parser.add_argument("--batch_size", type=int, default=32, help="size of the batches")
parser.add_argument("--lr", type=float, default=0.0002, help="adam: learning rate")
parser.add_argument("--b1", type=float, default=0.5, help="adam: decay of first order momentum of gradient")
parser.add_argument("--b2", type=float, default=0.999, help="adam: decay of first order momentum of gradient")
parser.add_argument("--decay_epoch", type=int, default=100, help="epoch from which to start lr decay")
parser.add_argument("--n_cpu", type=int, default=0, help="number of cpu threads to use during batch generation")
parser.add_argument("--img_height", type=int, default=256, help="size of image height")
parser.add_argument("--img_width", type=int, default=256, help="size of image width")
# parser.add_argument("--channels", type=int, default=3, help="number of image channels")
parser.add_argument("--sample_interval", type=int, default=500, help="interval between sampling of images from generators")
parser.add_argument("--checkpoint_interval", type=int, default=-1, help="interval between model checkpoints")
opt = parser.parse_args()
print(opt)

os.makedirs("images/%s" % opt.dataset_name, exist_ok=True)
os.makedirs("saved_models/%s" % opt.dataset_name, exist_ok=True)

cuda = True if torch.cuda.is_available() else False

# Loss functions
# criterion_GAN = torch.nn.MSELoss()
criterion_GAN = torch.nn.BCEWithLogitsLoss()
criterion_pixelwise = torch.nn.L1Loss()

# Calculate output of image discriminator (PatchGAN)
patch = (1, opt.img_height // 2 ** 4, opt.img_width // 2 ** 4)

# Initialize generator and discriminator
generator = GeneratorUNet(opt.n_categories+1, opt.n_categories)
discriminator = Discriminator(1)

if cuda:
    generator = generator.cuda()
    discriminator = discriminator.cuda()
    criterion_GAN.cuda()
    criterion_pixelwise.cuda()

if opt.epoch != 0:
    # Load pretrained models
    generator.load_state_dict(torch.load("saved_models/%s/generator_%d.pth" % (opt.dataset_name, opt.epoch)))
    discriminator.load_state_dict(torch.load("saved_models/%s/discriminator_%d.pth" % (opt.dataset_name, opt.epoch)))
else:
    # Initialize weights
    generator.apply(weights_init_normal)
    discriminator.apply(weights_init_normal)

# Optimizers
optimizer_G = torch.optim.Adam(generator.parameters(), lr=opt.lr, betas=(opt.b1, opt.b2))
optimizer_D = torch.optim.Adam(discriminator.parameters(), lr=opt.lr, betas=(opt.b1, opt.b2))

# Configure dataloaders
dirname = get_root_dir().joinpath('dataset', 'facies_200')
dataset_importer = DatasetImporter(dirname,
                                   train_ratio=0.8,
                                   data_scaling=True,
                                   n_categories=4)
train_dataloader = DataLoader(GeoDataset("train", dataset_importer), batch_size=opt.batch_size, num_workers=opt.n_cpu, shuffle=True)
test_dataloader = DataLoader(GeoDataset("test", dataset_importer), batch_size=10, num_workers=1, shuffle=True)

# Tensor type
Tensor = torch.cuda.FloatTensor if cuda else torch.FloatTensor


def sample_images(batches_done):
    """Saves a generated sample from the validation set"""
    imgs = next(iter(test_dataloader))
    real_A = Variable(imgs["B"].type(Tensor))
    real_B = Variable(imgs["A"].type(Tensor))
    fake_B = generator(real_A)
    img_sample = torch.cat((real_A.data, fake_B.data, real_B.data), -2)
    save_image(img_sample, "images/%s/%s.png" % (opt.dataset_name, batches_done), nrow=5, normalize=True)


# ----------
#  Training
# ----------

wandb.init(project='GeoLDM; unet_gan', config=opt)
prev_time = time.time()
for epoch in range(opt.epoch, opt.n_epochs):
    for i, batch in enumerate(train_dataloader):
        x, x_cond = batch

        # interpolate
        x = F.interpolate(x, size=(opt.img_height, opt.img_width), mode='nearest').float()  # (b c h w)
        x_cond = F.interpolate(x_cond, size=(opt.img_height, opt.img_width), mode='nearest').float()  # (b c+1 h w)
        if cuda:
            x = x.cuda()
            x_cond = x_cond.cuda()

        # Adversarial ground truths
        batch_size = x.shape[0]
        valid = Variable(Tensor(np.ones((batch_size, *patch))), requires_grad=False)  # (b 1 p p)
        fake = Variable(Tensor(np.zeros((batch_size, *patch))), requires_grad=False)  # (b 1 p p)

        # ------------------
        #  Train Generators
        # ------------------

        optimizer_G.zero_grad()

        # GAN loss
        fake_x = generator(x_cond)  # (b c h w)
        pred_fake = discriminator(torch.argmax(fake_x, dim=1, keepdim=True).float(),
                                  torch.argmax(x, dim=1, keepdim=True).float())  # (b 1 p p)
        loss_GAN = criterion_GAN(pred_fake.flatten(), valid.flatten())

        # content loss, L_c
        # conditional_region = (torch.argmax(x_cond, dim=1, keepdim=True) != opt.n_categories)  # (b 1 h w)
        # print('conditional_region.shape:', conditional_region.shape)
        # print('x.shape:', x.shape)
        # x_ = x[repeat(conditional_region, 'b 1 h w -> b c h w', c=x.shape[1])]
        # x_cond_ = x_cond[:, :-1, :, :]  # (b c h w); remove the mask channel
        # x_cond_ = x_cond_[repeat(conditional_region, 'b 1 h w -> b c h w', c=x_cond_.shape[1])]
        # print('x_.shape:', x_.shape)
        # print('x_cond_.shape:', x_cond_.shape)
        # content_loss = (x_ - x_cond_).abs().mean()  # todo: needs to be cross-entropy
        cond_loc = (torch.argmax(x_cond, dim=1, keepdim=True) != opt.n_categories)  # (b 1 h w)
        x_cond_ = x_cond[:,:-1,:,:]  # (b c h w)
        fake_x_cond = torch.where(condition=cond_loc, input=fake_x, other=(x_cond_ + 0.1) * 100)  # (b c h w); `(x_cond + 0.1) * 100)` to make its softmax to be polarized.
        fake_x_cond = rearrange(fake_x_cond, 'b c h w -> (b h w) c')
        x_cond_argmax = x_cond_.argmax(dim=1)  # (b h w); m: argmax
        x_cond_argmax = rearrange(x_cond_argmax, 'b h w -> (b h w)')
        content_loss = F.cross_entropy(input=fake_x_cond, target=x_cond_argmax)

        # Total loss
        content_loss_weight = 100
        loss_G = loss_GAN + content_loss_weight * content_loss
        wandb.log({'epoch': epoch, 'loss_G': loss_G, 'loss_GAN': loss_GAN, 'content_loss': content_loss})

        loss_G.backward()

        optimizer_G.step()

        # ---------------------
        #  Train Discriminator
        # ---------------------

        optimizer_D.zero_grad()

        # Real loss
        pred_real = discriminator(torch.argmax(x, dim=1, keepdim=True).float(),
                                  torch.argmax(x_cond, dim=1, keepdim=True).float())
        loss_real = criterion_GAN(pred_real, valid)

        # Fake loss
        pred_fake = discriminator(torch.argmax(fake_x.detach(), dim=1, keepdim=True).float(),
                                  torch.argmax(x_cond, dim=1, keepdim=True).float())
        loss_fake = criterion_GAN(pred_fake, fake)

        # Total loss
        loss_D = 0.5 * (loss_real + loss_fake)
        wandb.log({'epoch': epoch, 'loss_D': loss_D})

        loss_D.backward()
        optimizer_D.step()

        # --------------
        #  Log Progress
        # --------------

        # Determine approximate time left
        batches_done = epoch * len(train_dataloader) + i
        batches_left = opt.n_epochs * len(train_dataloader) - batches_done
        time_left = datetime.timedelta(seconds=batches_left * (time.time() - prev_time))
        prev_time = time.time()

        # Print log
        sys.stdout.write(
            "\r[Epoch %d/%d] [Batch %d/%d] [D loss: %f] [G loss: %f, adv: %f] ETA: %s"
            % (
                epoch,
                opt.n_epochs,
                i,
                len(train_dataloader),
                loss_D.item(),
                loss_G.item(),
                loss_GAN.item(),
                time_left,
            )
        )

        # If at sample interval save image
        # if batches_done % opt.sample_interval == 0:
        #     sample_images(batches_done)

    if opt.checkpoint_interval != -1 and epoch % opt.checkpoint_interval == 0:
        # Save model checkpoints
        torch.save(generator.state_dict(), "saved_models/%s/generator_%d.pth" % (opt.dataset_name, epoch))
        torch.save(discriminator.state_dict(), "saved_models/%s/discriminator_%d.pth" % (opt.dataset_name, epoch))
