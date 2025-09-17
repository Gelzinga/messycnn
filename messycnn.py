"""This is the file used to train the NN model. This model trains on a normalized pixel value of each pixel 
in a 28x28 image of some integer value 0-9. Purpose of this file is to create a NN and save the unique layers 
(Fully Connected Linear layer and Convolutional Layer). Saved as a '.pth' file at the end. The training process is incredibly slow
on cpu (72 Hours for a dataset of 10,000 images), and after that many epochs with the limited subset, obtained an accuracy in the upper 80%
range."""

# Necessary Imports
import snntorch as snn
from snntorch import surrogate
from snntorch import backprop
from snntorch import functional as SF
from snntorch import utils
from snntorch import spikeplot as splt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import torch.nn.functional as F
from torchvision.transforms.functional import adjust_contrast
import matplotlib.pyplot as plt
import numpy as np
import random
import time
import os
from pathlib import Path
import kagglehub

# Download latest version
# path = kagglehub.dataset_download("cdawn1/messy-vs-clean-room")
Train_data_path=Path("/home/gelzinga/MessyCNN/images/train")
Val_data_path=Path("/home/gelzinga/MessyCNN/images/val")
# print("Path to dataset files:", path)

# Dataloader Arguments
batch_size = 5
#data_path='J:/neuron-setup/assets/Images_for_Training' #MAKE SURE YOUR DATA PATH FOR TRAINNG IS OPEN ACCESS AND AVAILABLE TO GATHER.
# data_path =path
#subset = 60000 this variable isn't needed.
dtype = torch.float
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
start_time=time.time()
#I Highly recommend doing this training on a computer with a GPU. Greatly reduces training time. 

# Define the transform (Takes my 28x28 image and converts the pixels to their normalized, grayscale values)
transform = transforms.Compose([
            transforms.Resize((224, 224)),
            # transforms.Grayscale(),
            transforms.ToTensor(),
            transforms.Normalize((0,), (1,))])

# Retrieve the training and testing datasets

train_dataset = datasets.ImageFolder(root=Train_data_path, transform=transform)
validate_dataset=datasets.ImageFolder(root=Val_data_path, transform=transform)



# Create DataLoaders
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True,pin_memory=True,num_workers=5)
test_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False,pin_memory=True,num_workers=5)

# Neuron and Simulation Parameters
spike_grad = surrogate.fast_sigmoid(slope=25)
beta = 0.65
num_steps = 100



class Lambda(nn.Module):
    def __init__(self, func):
        super().__init__()
        self.func = func

    def forward(self, x):
        return self.func(x)

# Define named functions to replace lambda functions
def preprocess(x):
    return x.view(-1, 1, 28, 28)

def flatten(x):
    return x.view(x.size(0), -1)

# Define the model. Uncomment the conv_layer and lin_layer if you want new weights. Make sure the comment the current layer torch.load
# out as well.
conv_layer = nn.Conv2d(3, 32, kernel_size=3, stride=1, padding='same', bias=False)
conv_layer1 = nn.Conv2d(32, 48, kernel_size=3, stride=1, padding='same', bias=False)
conv_layer2 = nn.Conv2d(48, 64, kernel_size=3, stride=1, padding='same', bias=False)
conv_layer3 = nn.Conv2d(64, 128, kernel_size=3, stride=1, padding='same', bias=False)
#conv_layer = torch.load('discreteconvlayer.pth', map_location=torch.device('cpu'))

#lin_layer = torch.load('discretelinlayer.pth', map_location=torch.device('cpu'))
lin_layer = nn.Linear(112 * 112 * 128, 2, bias=False)

# Initialize Network
net = nn.Sequential(
                    conv_layer,
                    snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=True),
                    conv_layer1,
                    snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=True),
                    conv_layer2,
                    snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=True),
                    conv_layer3,
                    snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=True),
                    nn.MaxPool2d(2,2),
                    nn.Flatten(),
                    lin_layer,
                    snn.Leaky(beta=beta, spike_grad=spike_grad, init_hidden=True,output=True),
                    ).to(device)





def forward_pass_with_pixel_spikes(net, num_steps, spike_trains):
    mem_rec = []
    spk_rec = []
    utils.reset(net)

    for step in range(num_steps):
        spk_out, mem_out = net(spike_trains[:, :, :, :, step])
        spk_rec.append(spk_out)
        mem_rec.append(mem_out)

    return torch.stack(spk_rec), torch.stack(mem_rec)



def batch_accuracy(train_loader, net, num_steps):
    with torch.no_grad():
        total = 0
        acc = 0
        net.eval()

        train_loader = iter(train_loader)
        for data, targets in train_loader:
            data = data.to(device)
            targets = targets.to(device)
            spike_trains=vectorized_poisson_spike_trains(data,num_steps).to(device)
            spk_rec, _ = forward_pass_with_pixel_spikes(net, num_steps, spike_trains)

            acc += SF.accuracy_rate(spk_rec, targets) * spk_rec.size(1)
            total += spk_rec.size(1)

    return acc / total



optimizer = torch.optim.Adam(net.parameters(), lr=1e-4, betas=(0.9, 0.999))
loss_hist = []
test_acc_hist = []
counter = 0
num_epochs=200
loss_fn = SF.ce_rate_loss()
loss,accuracy=[],[]

def vectorized_poisson_spike_trains(batch_images, num_steps, spike_scaling=1.0):
    rate_matrix = batch_images.unsqueeze(-1) * spike_scaling
    rate_matrix = rate_matrix.expand(-1, -1, -1, -1, num_steps)
    return torch.bernoulli(rate_matrix)


# Outer training loop
for epoch in range(num_epochs):
    val_accuracy = 0
    val_loss=0
    # Training loop
    print(epoch) #Tells you what Epoch you are on
    end_time=time.time() # Something I added to see how long the training is taking.
    time_elapsed=end_time-start_time
    mins,secs=divmod(time_elapsed,60)
    print(f'Has been running {mins} minutes and {secs:.2f} seconds!') #prints time and how long it has been running
    for data, targets in iter(train_loader):
        data = data.to(device)
        targets = targets.to(device)
        # Generate spike trains using the Poisson process
        data = data.clamp(0, 1)
        spike_trains = vectorized_poisson_spike_trains(data, num_steps).to(device)



        net.train()
        spk_rec, _ = forward_pass_with_pixel_spikes(net, num_steps, spike_trains)


        loss_val = loss_fn(spk_rec, targets)


        optimizer.zero_grad()
        loss_val.backward()
        loss_val=loss_val.item()
        loss.append(loss_val)


        optimizer.step()
        # Store loss history
        loss_hist.append(loss_val)
        counter += 1

        if (epoch+1)%5==0:
            with torch.no_grad():
                net.eval()
                test_acc = batch_accuracy(test_loader, net, num_steps)
                test_acc=test_acc.item()
                accuracy.append(test_acc)
                print(f"Epoch {epoch + 1}, Test Acc: {test_acc * 100:.2f}%")
                test_acc_hist.append(test_acc)
                if val_accuracy < test_acc:
                    print("New Validation Accuracy!! Saving weights")
                    val_accuracy = test_acc
                    best_conv = conv_layer
                    best_lin = lin_layer
                    acc_model = net

print("finished code")

# torch.save(best_conv, "discreteconvlayer_contrast.pth") 
# torch.save(best_lin, "discretelinlayer_constrast.pth")

"""When this code is done running, you should have both a linear layer and convolutional layer saved."""
