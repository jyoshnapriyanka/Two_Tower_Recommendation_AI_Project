
import pandas as pd
import torch
import torch.nn as nn
import joblib
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset

Path("models").mkdir(exist_ok=True)

# Load datasets
products = pd.read_csv("data/products.csv")
interactions = pd.read_csv("data/interactions.csv")

# Encode users and products
user_encoder = LabelEncoder()
product_encoder = LabelEncoder()

interactions["user_idx"] = user_encoder.fit_transform(
    interactions["user_id"]
)
interactions["product_idx"] = product_encoder.fit_transform(
    interactions["product_id"]
)

num_users = len(user_encoder.classes_)
num_products = len(product_encoder.classes_)

# Two-Tower Model
class TwoTowerModel(nn.Module):
    def __init__(self, num_users, num_products, embedding_dim=32):
        super().__init__()

        self.user_embedding = nn.Embedding(
            num_users, embedding_dim
        )

        self.product_embedding = nn.Embedding(
            num_products, embedding_dim
        )

        self.user_tower = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, embedding_dim)
        )

        self.product_tower = nn.Sequential(
            nn.Linear(embedding_dim, 64),
            nn.ReLU(),
            nn.Linear(64, embedding_dim)
        )

    def forward(self, users, products):
        user_vector = self.user_tower(
            self.user_embedding(users)
        )

        product_vector = self.product_tower(
            self.product_embedding(products)
        )

        return (user_vector * product_vector).sum(dim=1)

    def get_all_product_vectors(self):
        product_ids = torch.arange(
            self.product_embedding.num_embeddings
        )

        return self.product_tower(
            self.product_embedding(product_ids)
        )


# Prepare training data
X_users = torch.tensor(
    interactions["user_idx"].values,
    dtype=torch.long
)

X_products = torch.tensor(
    interactions["product_idx"].values,
    dtype=torch.long
)

ratings = torch.tensor(
    interactions["rating"].values,
    dtype=torch.float32
)

dataset = TensorDataset(X_users, X_products, ratings)

loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True
)

# Initialize model
model = TwoTowerModel(num_users, num_products)

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.005
)

loss_function = nn.MSELoss()

# Training
print("Training Two-Tower Recommendation Model...")

for epoch in range(30):
    total_loss = 0

    for users, items, rating in loader:
        optimizer.zero_grad()

        predictions = model(users, items)

        loss = loss_function(predictions, rating)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    if (epoch + 1) % 5 == 0:
        print(
            f"Epoch {epoch+1}/30 | "
            f"Loss: {total_loss / len(loader):.4f}"
        )

# Save model and encoders
torch.save(
    model.state_dict(),
    "models/two_tower_model.pth"
)

joblib.dump(
    user_encoder,
    "models/user_encoder.pkl"
)

joblib.dump(
    product_encoder,
    "models/product_encoder.pkl"
)

print("\nModel training completed!")
print("Model saved successfully!")
