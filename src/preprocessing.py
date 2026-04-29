def merge_data(orders, items, products, reviews):
    df = orders.merge(items, on="order_id")
    df = df.merge(products, on="product_id")
    df = df.merge(reviews, on="order_id")

    return df