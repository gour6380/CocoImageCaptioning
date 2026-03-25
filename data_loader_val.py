
from vocabulary import Vocabulary
from torchvision import transforms
import torch.utils.data as data
import os
import torch
from PIL import Image
from pycocotools.coco import COCO
import numpy as np
import nltk
import json
import pickle
from tqdm import tqdm


def get_loader_val(transform, batch_size=1, num_workers=0, cocoapi_loc='./data'):
    """
    Creates a data loader for the validation dataset.

    Args:
        transform: Image transform.
        batch_size: Batch size (default=1).
        num_workers: Number of workers for data loading (default=0).
        cocoapi_loc: Path to COCO API directory (default='/opt').

    Returns:
        A PyTorch DataLoader for the validation dataset.
    """
    # Define paths for validation data
    img_folder = os.path.join(cocoapi_loc, 'cocoapi/images/val2014/')
    annotations_file = os.path.join(cocoapi_loc, 'cocoapi/annotations/captions_val2014.json')
    vocab_file = './vocab.pkl'

    # Create a dataset similar to CoCoDataset but for validation
    class CoCoValidationDataset(data.Dataset):
        def __init__(self, transform, batch_size, annotations_file, img_folder):
            self.transform = transform
            self.batch_size = batch_size
            self.img_folder = img_folder
            self.coco = COCO(annotations_file)

            # Get image IDs from the validation set
            self.img_ids = list(self.coco.imgs.keys())

            # Load vocabulary from file
            with open(vocab_file, 'rb') as f:
                self.vocab = pickle.load(f)

            # Define start_word, end_word for caption generation
            self.vocab.start_word = "<start>"
            self.vocab.end_word = "<end>"

        def __getitem__(self, index):
            # Get image ID
            img_id = self.img_ids[index]

            # Get image path
            path = self.coco.loadImgs(img_id)[0]['file_name']

            # Load and transform image
            image = Image.open(os.path.join(self.img_folder, path)).convert('RGB')
            image = self.transform(image)

            # Return transformed image and image ID
            return image, img_id

        def __len__(self):
            return len(self.img_ids)

    # Create dataset
    dataset = CoCoValidationDataset(
        transform=transform,
        batch_size=batch_size,
        annotations_file=annotations_file,
        img_folder=img_folder
    )

    # Create data loader
    data_loader = data.DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=False,  # Don't shuffle for validation
        num_workers=num_workers
    )

    return data_loader

def generate_captions(encoder, decoder, data_loader, device, vocab):
    """
    Generate captions for all images in the validation set.
    Returns: list of {"image_id": int, "caption": str}
    """
    encoder.eval()
    decoder.eval()

    results = []

    print("Generating captions for validation images...")
    with torch.no_grad():
        for _, (images, img_ids) in enumerate(tqdm(data_loader)):
            images = images.to(device)

            # encoder output: (B, embed_dim) or (B, ...)
            features = encoder(images)

            # decode one-by-one (safe for typical Udacity decoder.sample implementations)
            for b in range(features.size(0)):
                feat = features[b].unsqueeze(0).unsqueeze(1)  # (1, 1, feat_dim)

                output = decoder.sample(feat)

                # output might be a list, 1D tensor, or tensor on GPU
                if torch.is_tensor(output):
                    output_ids = output.detach().cpu().tolist()
                else:
                    output_ids = list(output)

                words = []
                for idx in output_ids:
                    word = vocab.idx2word[int(idx)]
                    if word == vocab.start_word:
                        continue
                    if word == vocab.end_word:
                        break
                    words.append(word)

                caption = " ".join(words)

                results.append({
                    "image_id": int(img_ids[b]),
                    "caption": caption,
                })

    return results

def save_results(results, output_file='captions_val2014_results.json'):
    """
    Save generated captions to a JSON file in COCO format.

    Args:
        results: List of dictionaries with image IDs and captions.
        output_file: Output JSON file name.
    """
    with open(output_file, 'w') as f:
        json.dump(results, f)

    print(f"Results saved to {output_file}")