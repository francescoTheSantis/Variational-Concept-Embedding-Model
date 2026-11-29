"""Plot the distribution of each concept in the cached train/val/test tensors.

For every dataset and seed found in the cache, saves figs/<dataset>/seed<k>/concept_distributions.pdf.
Datasets or seeds without all three cached splits are skipped.
Usage: python plot_concept_distributions.py
"""
import os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')  # only save the figures, do not open windows
import matplotlib.pyplot as plt

# Same cache folder used by main.py: <cache>/<dataset>/seed<k>/{train,val,test}.pt
ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(os.path.expanduser('~/.cache'), os.path.basename(ROOT))

DATASETS = ['mnist_even_odd', 'mnist_addition', 'mnist_addition_incomplete', 'celeba', 'cub', 'cebab', 'imdb']
SPLITS = {'Train': 'train', 'Val': 'val', 'Test': 'test'}
CONCEPT_NAMES = {
    'cebab': ['Food', 'Service', 'Ambiance', 'Noise'],
    'imdb': ['Acting', 'Storyline', 'Emotional Arousal', 'Cinematography'],
    'celeba': ['No Beard', 'Young', 'Attractive', 'Mouth Slightly Open',
               'Smiling', 'Wearing Lipstick', 'High Cheekbones'],
}


def plot(dataset, seed_dir, concepts):
    n_concepts = concepts['Train'].shape[1]
    names = CONCEPT_NAMES.get(dataset, [f'Concept {i}' for i in range(n_concepts)])
    values = np.unique(np.concatenate([c.ravel() for c in concepts.values()]))

    fig, axes = plt.subplots(len(SPLITS), n_concepts, figsize=(2.5 * n_concepts, 2.2 * len(SPLITS)),
                             sharex=True, sharey=True, squeeze=False)
    for row, (split, c) in enumerate(concepts.items()):
        for col in range(n_concepts):
            ax = axes[row, col]
            probs = [(c[:, col] == v).mean() for v in values]
            ax.bar(range(len(values)), probs, color='tab:blue')
            for x, p in enumerate(probs):
                ax.text(x, p, f'{p:.2f}', ha='center', va='bottom', fontsize=8)
            ax.set_xticks(range(len(values)), [f'{v:g}' for v in values])
            ax.set_ylim(0, 1.1)
            if row == 0:
                ax.set_title(names[col])
            if col == 0:
                ax.set_ylabel(f'{split} (n={len(c)})\nProbability')
            if row == len(SPLITS) - 1:
                ax.set_xlabel('Concept value')

    fig.suptitle(f'Concept distributions: {dataset}, {seed_dir}')
    fig.tight_layout()
    out_dir = os.path.join(ROOT, 'figs', dataset, seed_dir)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, 'concept_distributions.pdf')
    fig.savefig(out)
    plt.close(fig)
    print(f'Saved {out}')


for dataset in DATASETS:
    dataset_dir = os.path.join(CACHE_DIR, dataset)
    seed_dirs = sorted(d for d in os.listdir(dataset_dir) if d.startswith('seed')) if os.path.isdir(dataset_dir) else []
    if not seed_dirs:
        print(f'Skipping {dataset}: no pre-processed data')
        continue
    for seed_dir in seed_dirs:
        paths = {name: os.path.join(dataset_dir, seed_dir, f'{file}.pt') for name, file in SPLITS.items()}
        if not all(os.path.exists(p) for p in paths.values()):
            print(f'Skipping {dataset}/{seed_dir}: incomplete splits')
            continue
        # The cached loaders wrap a TensorDataset(embeddings, concepts, labels)
        concepts = {name: torch.load(p, weights_only=False).dataset.tensors[1].cpu().numpy()
                    for name, p in paths.items()}
        plot(dataset, seed_dir, concepts)
