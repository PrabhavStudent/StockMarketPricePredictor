import torch
import torch.nn as nn
import torch.optim as optim

class Generator(nn.Module):
    def __init__(self, input_size=2, hidden_size=16, output_size=1):
        super(Generator, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)
        self.tanh = nn.Tanh()

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out)
        out = self.tanh(out)
        return out

class Discriminator(nn.Module):
    def __init__(self, input_size=2, hidden_size=128):
        super(Discriminator, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc = nn.Linear(hidden_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        out = self.sigmoid(out)
        return out

def train_gan(generator, discriminator, data_loader, num_epochs=100, lr_g=0.0001, lr_d=0.0005, device="cpu"):
    criterion = nn.BCELoss()
    optimizer_g = optim.Adam(generator.parameters(), lr=lr_g)
    optimizer_d = optim.Adam(discriminator.parameters(), lr=lr_d)

    for epoch in range(num_epochs):
        for real_data in data_loader:
            batch_size = real_data.size(0)
            real_data = real_data.float().to(device)

            optimizer_d.zero_grad()
            labels_real = torch.ones(batch_size, 1).to(device)
            output_real = discriminator(real_data)
            loss_real = criterion(output_real, labels_real)

            noise = torch.randn(batch_size, real_data.size(1), 2).to(device)
            fake_data = generator(noise)

            fake_data_with_sentiment = torch.cat((fake_data, torch.zeros_like(fake_data)), dim=2)
            labels_fake = torch.zeros(batch_size, 1).to(device)
            output_fake = discriminator(fake_data_with_sentiment.detach())
            loss_fake = criterion(output_fake, labels_fake)

            loss_d = loss_real + loss_fake
            loss_d.backward()
            optimizer_d.step()

            optimizer_g.zero_grad()
            labels_gen = torch.ones(batch_size, 1).to(device)
            output_gen = discriminator(fake_data_with_sentiment)
            loss_g = criterion(output_gen, labels_gen)
            loss_g.backward()
            optimizer_g.step()

        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{num_epochs}], Loss D: {loss_d.item():.4f}, Loss G: {loss_g.item():.4f}")

if __name__ == "__main__":
    print("GAN model updated to include sentiment features.")
