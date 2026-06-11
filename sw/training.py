import numpy as np

import torch
from torch import optim
from torch import nn
from torch.utils.data import DataLoader

import torch.nn.functional as F
import torchvision.datasets as datasets
import torchvision.transforms as transforms

import torchmetrics
from tqdm import tqdm

batch_size = 50
#creates training data for CNN, transforms to tensor
train_dataset = datasets.MNIST(root="mnist-data/", download=True, train=True, transform=transforms.ToTensor())
#creates a dataloader for training data
train_loader = DataLoader(dataset=train_dataset, batch_size=batch_size, shuffle=True)
#creates test data for CNN, transforms to tensor
test_dataset = datasets.MNIST(root="mnist-data/", download=True, train=False, transform=transforms.ToTensor())
#creates a dataloader for test data
test_loader = DataLoader(dataset=test_dataset, batch_size=batch_size, shuffle=True)

"""
Defines a traditional convolutional network with
2 convolutional layers
2 max-pooling layers
1 fully-connected layer
"""
class CNN(nn.Module):
    #constructor for CNN instance
    def __init__(self, in_channels, num_classes):

        super(CNN, self).__init__();

        #conv1 outputs 1 feature map
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=1, kernel_size=3, padding=0)
        #dimensional reduction by half of current pixel width
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        #fc1 maps 1 channel 13px by 13px data down to output target size
        self.fc1 = nn.Linear(1 * 13 * 13, num_classes)
    
    #defines the forward pass of tensor 'x' through the network
    def forward(self, x):
        x = F.relu(self.conv1(x)) 
        x = self.pool(x)           
        x = x.reshape(x.shape[0], -1) #reduces data to linear dimension  
        x = self.fc1(x)           
        return x

device = "cuda" if torch.cuda.is_available() else "cpu"
"""
Instantiating a CNN class
@param:
in_channels=1 to represent grayscale color parameter
num_classes=10 to represent the 10 possible outcomes (digits 0-9)
to(device) sends weights and biases to selected device
"""
model = CNN(in_channels=1, num_classes=10).to(device)

criterion = nn.CrossEntropyLoss() #define loss function 
optimizer = optim.Adam(model.parameters(), lr=0.001) #define optimizer

#training loop
num_epochs=10
for epoch in range(num_epochs):
    #iterate over training batches
    print(f"Epoch [{epoch + 1}/{num_epochs}]")
    loop = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{num_epochs}]", leave=True)
    for batch_index, (data, targets) in enumerate(loop):
        data = data.to(device)
        targets = targets.to(device)

        #forward pass
        scores = model(data)
        loss = criterion(scores, targets) #calculate loss

        #backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step() #weights adjusted for next batch of data

acc = torchmetrics.Accuracy(task="multiclass", num_classes=10).to(device)
precision = torchmetrics.Precision(task="multiclass", num_classes=10).to(device)
recall = torchmetrics.Recall(task="multiclass", num_classes=10).to(device)

model.eval() #set model to evaluation mode
#evaluation loop
with torch.no_grad():
   for images, labels in test_loader:
       #get predicted probabilities for test data batch
       outputs = model(images)
       _, preds = torch.max(outputs, 1)
       acc(preds, labels)
       precision(preds, labels)
       recall(preds, labels)

#compute total test accuracy
test_accuracy = acc.compute()
print(f"Test accuracy: {test_accuracy}")

#save the weights inside of pth file in current directory
torch.save(model.state_dict(), 'mnist_weights_fp32.pth')

"""
Post-training quantization process
Converting FP32 weights to INT8 to allow for a significant speed increase in the inference process
as well as conserving hardware on the FPGA.
"""

print("\nStarting quantization FP32 to INT8 (N = 8, Q = 4)\n")
N = 8   #total bit width fed into convolver module
Q = 4   #number of fractional bits

#boundaries for signed 8-bit integer
MIN_VAL = -(2 ** (N - 1)) + 1 # -128
MAX_VAL = (2 ** (N - 1)) - 1  #  127

def fp32_to_int8(fp32weights, q_bits):
    fp32_numpy = fp32weights.detach().cpu().numpy() #moves tensor to CPU and converts to numpy array
    scaled = fp32_numpy * (2 ** q_bits) #scales each weight in the array by Q to the right
    rounded = np.trunc(scaled + np.sign(scaled) * 0.5) #nearest neighbor rounding
    return torch.from_numpy(rounded).to(torch.int8)

q_weights = {} #quantized weights
state_dict = model.state_dict()

#quantizing weights for every layer
for layer_name, weight_tensor in state_dict.items():
    q_array = fp32_to_int8(weight_tensor, Q)
    q_weights[layer_name] = q_array

#save the weights inside of pth file in current directory
torch.save(q_weights, 'mnist_weights_int8.pth')

print("\nFinished quantization FP32 to INT8 (N = 8, Q = 4)\n")

"""
Testing the accuracy of new quantized weights.
"""

#load saved INT8 weights file
try:
    int8_state_dict = torch.load('mnist_weights_int8.pth', map_location=device)
    print("Successfully loaded 'mnist_weights_int8.pth'!")
except FileNotFoundError:
    print("Error: Could not find your quantized weights file. Run your training script first.")
    exit()

#dequantization simulation
simulated_fp32_state_dict = {}

for layer_name, int8_tensor in int8_state_dict.items():
    #convert the int8 tensor to a float, and divide by 2^Q (16)
    #this places the decimal point back where it belongs, preserving the rounded steps
    approx_float_tensor = int8_tensor.to(torch.float32) / (2 ** Q)
    simulated_fp32_state_dict[layer_name] = approx_float_tensor

#load these simulated weights into a fresh model instance
model = CNN(in_channels=1, num_classes=10).to(device)
model.load_state_dict(simulated_fp32_state_dict)
model.eval()

#run the Accuracy Metric evaluation loop
acc = torchmetrics.Accuracy(task="multiclass", num_classes=10).to(device)

print("Evaluating the simulated 8-bit hardware network on the test set...")
with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        acc(preds, labels)

# Compute and print the final accuracy
quantized_accuracy = acc.compute()
print(f"\n==========================================")
print(f"Quantized Model Test Accuracy: {quantized_accuracy * 100:.2f}%")
print(f"==========================================")
