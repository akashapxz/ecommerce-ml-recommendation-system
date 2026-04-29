import pandas as pd

def load_data():
    orders = pd.read_csv("data/olist/orders.csv")
    items = pd.read_csv("data/olist/order_items.csv")
    products = pd.read_csv("data/olist/products.csv")
    reviews = pd.read_csv("data/olist/reviews.csv")

    return orders, items, products, reviews