"""Does gray-world white balance actually improve fidelity on EUVP?"""
import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


def gray_world(image):
    x = image.astype(np.float32)
    means = x.mean(axis=(0, 1))
    gains = np.divide(means.mean(), means, out=np.ones(3), where=means > 0)
    return np.clip(np.rint(x * gains), 0, 255).astype(np.uint8)


def read(path):
    with Image.open(path) as im:
        return np.array(im.convert('RGB'))


def pairs(root):
    def index(folder):
        return {f.name: f for f in folder.iterdir() if f.suffix.lower() in {'.jpeg', '.jpg', '.png'}}
    sources, targets = index(root / 'Inp'), index(root / 'GTr')
    if not sources or sources.keys() != targets.keys():
        raise ValueError('Expected matching, nonempty Inp and GTr folders')
    for name in sorted(sources):
        yield sources[name], targets[name]


def evaluate(root):
    results = []
    for source, target in pairs(root):
        x, ref = read(source), read(target)
        if x.shape != ref.shape:
            raise ValueError(f'Size mismatch for {source.name}')
        raw, balanced = [structural_similarity(ref, image, channel_axis=2, data_range=255)
                         for image in (x, gray_world(x))]
        results.append((source.name, raw, balanced, balanced - raw))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--csv', type=Path)
    args = parser.parse_args()
    rows = evaluate(args.root)
    if args.csv:
        with args.csv.open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['image', 'raw_ssim', 'gray_world_ssim', 'delta'])
            writer.writerows(rows)
    scores = np.array([r[1:] for r in rows])
    print('Pairs:', len(rows))
    print('Mean SSIM (raw, corrected) and change:', scores.mean(axis=0))
    print('Improved:', (scores[:, 2] > 0).sum(), 'Worse:', (scores[:, 2] < 0).sum())
