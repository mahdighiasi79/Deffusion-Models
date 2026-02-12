import math

import torch
import torch.nn.functional as F
from ex02_helpers import extract
from tqdm import tqdm

from torchvision.transforms import ToPILImage
import matplotlib.pyplot as plt


def linear_beta_schedule(beta_start, beta_end, timesteps):
    """
    standard linear beta/variance schedule as proposed in the original paper
    """
    return torch.linspace(beta_start, beta_end, timesteps)


# TODO: Transform into task for students
def cosine_beta_schedule(timesteps, s=0.008):
    """
    cosine schedule as proposed in https://arxiv.org/abs/2102.09672
    """
    # TODO (2.3): Implement cosine beta/variance schedule as discussed in the paper mentioned above
    f_start = math.pow(math.cos((s / (s + 1)) * math.pi * 0.5), 2)
    steps = torch.arange(timesteps) + 1
    alpha_hats = torch.pow(torch.cos((((steps / timesteps) + s) / (s + 1)) * math.pi * 0.5), 2) / f_start
    shifted_alpha_hats = torch.cat((torch.tensor(f_start).unsqueeze(0), alpha_hats[:-1]))
    betas = 1 - (alpha_hats / shifted_alpha_hats)
    betas[0] = 1 - alpha_hats[0]
    betas = torch.min(betas, torch.zeros(timesteps) + 0.999)
    return betas


def sigmoid_beta_schedule(beta_start, beta_end, timesteps):
    """
    sigmoidal beta schedule - following a sigmoid function
    """
    # TODO (2.3): Implement a sigmoidal beta schedule. Note: identify suitable limits of where you want to sample the sigmoid function.
    # Note that it saturates fairly fast for values -x << 0 << +x
    s_limit = 5
    steps = torch.arange(timesteps) + 1
    betas = (torch.sigmoid(s_limit * ((2 * steps / timesteps) - 1)) * (beta_end - beta_start)) + beta_start
    return betas


class Diffusion:

    # TODO (2.4): Adapt all methods in this class for the conditional case. You can use y=None to encode that you want to train the model fully unconditionally.

    def __init__(self, timesteps, get_noise_schedule, img_size, device="cuda"):
        """
        Takes the number of noising steps, a function for generating a noise schedule as well as the image size as input.
        """
        self.timesteps = timesteps

        self.img_size = img_size
        self.device = device

        # define beta schedule
        self.betas = get_noise_schedule(self.timesteps).to(device)

        # TODO (2.2): Compute the central values for the equation in the forward pass already here so you can quickly use them in the forward pass.
        # Note that the function torch.cumprod may be of help

        # define alphas
        # TODO
        self.alphas = 1 - self.betas
        self.alpha_hats = torch.cumprod(self.alphas, dim=0).to(self.device)

        # calculations for diffusion q(x_t | x_{t-1}) and others
        # TODO

        # calculations for posterior q(x_{t-1} | x_t, x_0)
        # TODO

    @torch.no_grad()
    def p_sample(self, model, x, t, t_index, cls):
        # TODO (2.2): implement the reverse diffusion process of the model for (noisy) samples x and timesteps t. Note that x and t both have a batch dimension
        # Equation 11 in the paper
        # Use our model (noise predictor) to predict the mean
        s = 3
        batch_size = x.shape[0]
        predicted_noise = ((1 - s) * model(x, t_index, torch.zeros(batch_size,).long().to(self.device))) + (s * model(x, t_index, cls))
        alpha = self.alphas[t].view(batch_size, 1, 1, 1)
        beta = self.betas[t].view(batch_size, 1, 1, 1)
        alpha_hat = self.alpha_hats[t].view(batch_size, 1, 1, 1)

        x_previous = ((1 / torch.pow(alpha, 0.5)) * (
                x - ((beta / torch.pow(1 - alpha_hat, 0.5)) * predicted_noise))) + (
                             torch.pow(beta, 0.5) * torch.randn(x.shape).to(self.device))

        # TODO (2.2): The method should return the image at timestep t-1.
        return x_previous

    # Algorithm 2 (including returning all images)
    @torch.no_grad()
    def sample(self, model, image_size, cls, batch_size=16, channels=3):
        # TODO (2.2): Implement the full reverse diffusion loop from random noise to an image, iteratively ''reducing'' the noise in the generated image.
        generated_image = torch.randn(batch_size, channels, image_size, image_size).to(self.device)
        for i in reversed(range(len(self.betas))):
            generated_image = self.p_sample(model, generated_image, torch.full((batch_size,), i).to(self.device),
                                            torch.full((batch_size,), i + 1).to(self.device), cls)

            # visualizing the generation process
            # if i % 100 == 0:
            #     for image in generated_image:
            #         image_visualization = image.cpu().detach()
            #         converter = ToPILImage()
            #         pil_image = converter(image_visualization)
            #         plt.imshow(pil_image)
            #         plt.show()

        # TODO (2.2): Return the generated images
        return generated_image

    # forward diffusion (using the nice property)
    def q_sample(self, x_zero, t, noise=None):
        # TODO (2.2): Implement the forward diffusion process using the beta-schedule defined in the constructor; if noise is None, you will need to create a new noise vector, otherwise use the provided one.
        if noise is None:
            noise = torch.randn(x_zero.shape, device=self.device)

        batch_size = x_zero.shape[0]
        alpha_t = self.alpha_hats[t].view(batch_size, 1, 1, 1)

        return torch.pow(alpha_t, 0.5) * x_zero + torch.pow(1 - alpha_t, 0.5) * noise

    def p_losses(self, denoise_model, x_zero, t, cls, noise=None, loss_type="l1", track_gradients=True):
        # TODO (2.2): compute the input to the network using the forward diffusion process and predict the noise using the model; if noise is None, you will need to create a new noise vector, otherwise use the provided one.
        if noise is None:
            noise = torch.randn(x_zero.shape, device=self.device)
        batch_size, channels, image_height, image_width = x_zero.shape
        noisy_image = self.q_sample(x_zero, t, noise)
        if not track_gradients:
            with torch.inference_mode():
                predicted_noise = denoise_model(noisy_image, t, cls)
        else:
            predicted_noise = denoise_model(noisy_image, t, cls)

        if loss_type == 'l1':
            # TODO (2.2): implement an L1 loss for this task
            loss = torch.abs(noise - predicted_noise)
            loss = torch.sum(loss) / (batch_size * channels * image_height * image_width)

        elif loss_type == 'l2':
            # TODO (2.2): implement an L2 loss for this task
            loss = torch.pow(noise - predicted_noise, 2)
            loss = torch.sum(loss) / (batch_size * channels * image_height * image_width)

        else:
            raise NotImplementedError()

        return loss
