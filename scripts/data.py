"""Rebuild small balanced public image subsets with Python 3 and curl."""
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


def doodle(pixels):
    # Horizontal shear about the middle row, with a small translation.
    tilt = rng.choice([-1, 1]) * rng.uniform(.18, .38)
    dx, dy = rng.randint(-2, 2), rng.randint(-2, 2)
    out = bytearray(PIXELS)
    for i, shade in enumerate(pixels):
        y, x = divmod(i, 28)
        x += round(tilt * (y - 14)) + dx
        y += dy
        if 0 <= x < 28 and 0 <= y < 28:
            out[y*28+x] = shade
    return out


for split, size in [('train', 400), ('t10k', 60)]:
    images, labels = idx(split, 'images', 2051), idx(split, 'labels', 2049)
    digits, doodles = [], []
    for label in range(10):
        indices = rng.sample([i for i, y in enumerate(labels) if y == label], 2*size)
        for k, i in enumerate(indices):
            pixels = images[i*PIXELS:(i+1)*PIXELS]
            if k < size:
                digits.append((label, pixels))
            else:
                doodles.append((label, doodle(pixels)))
    suffix = '-train' if split == 'train' else '-test'
    write('digits'+suffix, digits)
    write('doodles'+suffix, doodles)

train, test = [], []
for label, category in enumerate(['apple', 'bicycle', 'fish', 'house', 'star', 'umbrella']):
    url = f'https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{category}.npy'
    data = fetch(url, '--range', f'0-{1024+700*PIXELS}')
    assert data.startswith(b'\x93NUMPY\x01')
    start = 10 + struct.unpack_from('<H', data, 8)[0]
    assert b'|u1' in data[:start] and b'784' in data[:start]
    assert len(data) >= start + 700*PIXELS
    for i in range(700):
        j = start + i*PIXELS
        (train if i < 600 else test).append((label, data[j:j+PIXELS]))
write('quick-train', train)
write('quick-test', test)
