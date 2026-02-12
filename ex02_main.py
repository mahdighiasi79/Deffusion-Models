import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW, Adam
from torchvision.transforms import Compose, ToTensor, Lambda, ToPILImage, CenterCrop, Resize
from torchvision import datasets, transforms
from tqdm import tqdm
import numpy as np
from pathlib import Path
import os

from ex02_model import Unet
from ex02_diffusion import Diffusion, linear_beta_schedule, sigmoid_beta_schedule, cosine_beta_schedule
from torchvision.utils import save_image

import matplotlib.pyplot as plt

import argparse


def parse_args():
    parser = argparse.ArgumentParser(description='Train a neural network to diffuse images')
    parser.add_argument('--batch_size', type=int, default=128, help='input batch size for training (default: 64)')
    parser.add_argument('--timesteps', type=int, default=1000, help='number of timesteps for diffusion model (default: 100)')
    parser.add_argument('--epochs', type=int, default=10, help='number of epochs to train (default: 5)')
    parser.add_argument('--lr', type=float, default=2e-4, help='learning rate (default: 0.003)')
    # parser.add_argument('--momentum', type=float, default=0.9, help='SGD momentum (default: 0.9)')
    parser.add_argument('--no_cuda', action='store_true', default=False, help='disables CUDA training')
    # parser.add_argument('--seed', type=int, default=1, help='random seed (default: 1)')
    parser.add_argument('--log_interval', type=int, default=100, help='how many batches to wait before logging training status')
    parser.add_argument('--save_model', action='store_true', default=False, help='For Saving the current Model')
    parser.add_argument('--run_name', type=str, default="DDPM")
    parser.add_argument('--dry_run', action='store_true', default=False, help='quickly check a single pass')
    return parser.parse_args()


def sample_and_save_images(n_images, diffusor, image_size, cls, channels, model, device, store_path):
    # TODO: Implement - adapt code and method signature as needed
    for i in range(n_images):
        generated_image = diffusor.sample(model, image_size, cls, args.batch_size, channels)
        save_image(generated_image, store_path + "\\image" + str(i) + ".png")


def validation_loss(model, testloader, diffusor, device, args):
    # TODO: Implement - adapt code and method signature as needed
    timesteps = args.timesteps
    pbar = tqdm(testloader)
    model.eval()
    loss = 0
    for step, (images, labels) in enumerate(pbar):

        images = images.to(device)
        labels = labels.to(device)
        labels += 1

        t = torch.randint(0, timesteps, (len(images),), device=device).long()
        loss += diffusor.p_losses(model, images, t, labels, loss_type="l2", track_gradients=False)

    loss /= len(pbar)

    print("Validation Loss: {}".format(loss))
    return loss


def train(model, trainloader, optimizer, diffusor, epoch, device, args):
    batch_size = args.batch_size
    timesteps = args.timesteps
    model.train(True)
    pbar = tqdm(trainloader)
    for step, (images, labels) in enumerate(pbar):

        images = images.to(device)
        label_mask = torch.bernoulli(torch.full(labels.shape, 1 - model.p_uncond)).long()
        labels += 1
        labels *= label_mask
        labels = labels.to(device)
        optimizer.zero_grad()

        # Algorithm 1 line 3: sample t uniformly for every example in the batch
        t = torch.randint(0, timesteps, (len(images),), device=device).long()
        loss = diffusor.p_losses(model, images, t, labels, loss_type="l2")

        loss.backward()
        optimizer.step()

        if step % args.log_interval == 0:
            print('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, step * len(images), len(trainloader.dataset),
                100. * step / len(trainloader), loss.item()))
        if args.dry_run:
            break


def test_loss(model, testloader, diffusor, device, args):
    # TODO (2.2): implement testing functionality, including generation of stored images.
    noise_L2_loss = validation_loss(model, testloader, diffusor, device, args)
    print("Test Loss: {}".format(noise_L2_loss))


def run(args):
    timesteps = args.timesteps
    image_size = 32  # TODO (2.5): Adapt to new dataset
    channels = 3
    epochs = args.epochs
    batch_size = args.batch_size
    device = "cuda" if not args.no_cuda and torch.cuda.is_available() else "cpu"

    model = Unet(dim=image_size, channels=channels, dim_mults=(1, 2, 4,)).to(device)
    optimizer = Adam(model.parameters(), lr=args.lr)

    my_scheduler = lambda x: linear_beta_schedule(1e-4, 0.02, x)
    diffusor = Diffusion(timesteps, my_scheduler, image_size, device)

    linear_betas = linear_beta_schedule(1e-4, 0.02, timesteps)
    cosine_betas = cosine_beta_schedule(timesteps)
    sigmoid_betas = sigmoid_beta_schedule(1e-4, 0.02, timesteps)

    liner_alphas = 1.0 - linear_betas
    cosine_alphas = 1.0 - cosine_betas
    sigmoid_alphas = 1.0 - sigmoid_betas
    linear_alpha_hats = np.cumprod(liner_alphas)
    cosine_alpha_hats = np.cumprod(cosine_alphas)
    sigmoid_alpha_hats = np.cumprod(sigmoid_alphas)

    plt.plot(linear_alpha_hats, label="linear alpha hats")
    plt.plot(cosine_alpha_hats, label="cosine alpha hats")
    plt.plot(sigmoid_alpha_hats, label="sigmoid alpha hats")
    plt.legend()
    plt.show()

    # define image transformations (e.g. using torchvision)
    transform = Compose([
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),    # turn into torch Tensor of shape CHW, divide by 255
        transforms.Lambda(lambda t: (t * 2) - 1)   # scale data to [-1, 1] to aid diffusion process
    ])
    reverse_transform = Compose([
        Lambda(lambda t: (t.clamp(-1, 1) + 1) / 2),
        Lambda(lambda t: t.permute(1, 2, 0)),  # CHW to HWC
        Lambda(lambda t: t * 255.),
        Lambda(lambda t: t.numpy().astype(np.uint8)),
        ToPILImage(),
    ])

    dataset = datasets.CIFAR10('/proj/aimi-adl/CIFAR10/', download=True, train=True, transform=transform)
    trainset, valset = torch.utils.data.random_split(dataset, [int(len(dataset) * 0.9), len(dataset) - int(len(dataset) * 0.9)])
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    valloader = DataLoader(valset, batch_size=batch_size, shuffle=False)

    # Download and load the test data
    testset = datasets.CIFAR10('/proj/aimi-adl/CIFAR10/', download=True, train=False, transform=transform)
    testloader = DataLoader(testset, batch_size=int(batch_size/2), shuffle=True)

    for epoch in range(epochs):
        train(model, trainloader, optimizer, diffusor, epoch, device, args)
        validation_loss(model, valloader, diffusor, device, args)

    test_loss(model, testloader, diffusor, device, args)

    save_path = "images"  # TODO: Adapt to your needs
    n_images = 1
    cls = torch.randint(1, 11, (batch_size,)).long().to(device)
    sample_and_save_images(n_images, diffusor, image_size, cls, channels, model, device, save_path)
    torch.save(model.state_dict(), os.path.join(args.run_name, f"ckpt.pt"))


if __name__ == '__main__':
    args = parse_args()
    # TODO (2.2): Add visualization capabilities
    run(args)
