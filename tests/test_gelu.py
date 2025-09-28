import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

x = torch.linspace(-5, 5, 200)
relu_y = F.relu(x)
gelu_y = F.gelu(x)

plt.plot(x.numpy(), relu_y.numpy(), label='ReLU')
plt.plot(x.numpy(), gelu_y.numpy(), label='GELU')
plt.legend()
plt.title("ReLU vs GELU")
plt.savefig("ReLU-vs-GELU.png")
