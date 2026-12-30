"""Rebuild small balanced public image subsets with Python 3 and curl."""
import ast
import gzip
import random
import struct
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / 'site/data'
OUT.mkdir(parents=True, exist_ok=True)
rng = random.Random(42)
PIXELS = 784


def fetch(url, *flags):
    return subprocess.check_output(['curl', '-fsSL', '--retry', '3', *flags, url])


def write(name, rows):
    # Each split is independently shuffled. One label byte, then row-major pixels.
    rng.shuffle(rows)
    data = b''.join(bytes([label]) + pixels for label, pixels in rows)
    path = OUT / (name + '.gz')
    path.write_bytes(gzip.compress(data, compresslevel=9, mtime=0))
    print(path.name, len(rows), path.stat().st_size, flush=True)


def idx(split, kind, magic):
    url = f'https://storage.googleapis.com/cvdf-datasets/mnist/{split}-{kind}-idx{magic % 256}-ubyte.gz'
    data = gzip.decompress(fetch(url))
    code, count = struct.unpack_from('>II', data)
    assert code == magic
    offset = 16 if kind == 'images' else 8
    assert len(data) == offset + count * (PIXELS if offset == 16 else 1)
    return data[offset:]



for split, size in [('train', 1600), ('t10k', 150)]:
    images, labels = idx(split, 'images', 2051), idx(split, 'labels', 2049)
    digits = []
    for label in range(10):
        indices = rng.sample([i for i, y in enumerate(labels) if y == label], size)
        digits.extend((label, images[i*PIXELS:(i+1)*PIXELS]) for i in indices)
    write('digits-train' if split == 'train' else 'digits-test', digits)

categories = ['apple', 'bicycle', 'cat', 'fish', 'house', 'lightning', 'star', 'sun', 'tree', 'umbrella']
train, test = [], []
seen = set()
for label, category in enumerate(categories):
    url = f'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{category}.npy'
    data = fetch(url, '--range', f'0-{1024+2000*PIXELS}')
    assert data.startswith(b'\x93NUMPY\x01')
    start = 10 + struct.unpack_from('<H', data, 8)[0]
    meta = ast.literal_eval(data[10:start].decode('ascii'))
    assert meta['descr'] == '|u1' and not meta['fortran_order'] and meta['shape'][1] == PIXELS
    assert len(data) >= start + 2000*PIXELS, (category, len(data))
    sketches = []
    for i in range(2000):
        j = start + i*PIXELS
        pixels = data[j:j+PIXELS]
        if pixels not in seen and sum(pixels) > 25*255:
            seen.add(pixels)
            sketches.append((label, pixels))
    sample = rng.sample(sketches, 1850)
    train.extend(sample[:1700])
    test.extend(sample[1700:])
write('quick-train', train)
write('quick-test', test)
