import dask.dataframe as dd
from PIL import Image


class ImageTextDataset:
    def __init__(self, parquet_path):
        self.dataset = dd.read_parquet(parquet_path)

    def __index__(self, idx):
        row = self.dataset.iloc[idx]
        image_path, prompt = row["image_path"], row["prompt"]

        image = Image.open(image_path)

        return {"image": image, "prompt": prompt}

    def __len__(self):
        return len(self.dataset)
