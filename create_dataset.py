
import pandas as pd
import numpy as np
from pathlib import Path

Path("data").mkdir(exist_ok=True)

np.random.seed(42)

products = [
    ("P001", "Laptop", "Electronics", 55000),
    ("P002", "Smartphone", "Electronics", 25000),
    ("P003", "Headphones", "Electronics", 2000),
    ("P004", "Smart Watch", "Electronics", 5000),
    ("P005", "Keyboard", "Electronics", 1500),
    ("P006", "Mouse", "Electronics", 800),
    ("P007", "T-Shirt", "Fashion", 700),
    ("P008", "Jeans", "Fashion", 1800),
    ("P009", "Shoes", "Fashion", 2500),
    ("P010", "Jacket", "Fashion", 3500),
    ("P011", "Python Book", "Books", 600),
    ("P012", "AI Book", "Books", 900),
    ("P013", "Novel", "Books", 400),
    ("P014", "Data Science Book", "Books", 850),
    ("P015", "Coffee Maker", "Home", 3000),
    ("P016", "Blender", "Home", 2200),
    ("P017", "Table Lamp", "Home", 1200),
    ("P018", "Backpack", "Fashion", 1600),
    ("P019", "Tablet", "Electronics", 30000),
    ("P020", "Monitor", "Electronics", 12000)
]

product_df = pd.DataFrame(
    products,
    columns=["product_id", "product_name", "category", "price"]
)

users = [f"U{i:03d}" for i in range(1, 101)]

interactions = []

for user in users:
    preferred_categories = np.random.choice(
        ["Electronics", "Fashion", "Books", "Home"],
        size=2,
        replace=False
    )

    for _ in range(15):
        category = np.random.choice(preferred_categories)
        available = product_df[
            product_df["category"] == category
        ]

        product = available.sample(1).iloc[0]

        interactions.append({
            "user_id": user,
            "product_id": product["product_id"],
            "rating": np.random.choice([3, 4, 5]),
            "interaction": "purchase"
        })

interaction_df = pd.DataFrame(interactions)

product_df.to_csv("data/products.csv", index=False)
interaction_df.to_csv("data/interactions.csv", index=False)

print("Dataset created successfully!")
print("Products:", len(product_df))
print("Users:", len(users))
print("Interactions:", len(interaction_df))
print("\nProduct sample:")
print(product_df.head())
