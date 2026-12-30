# Neural Net Playground · Heartbeats

Train a neural network in your browser, inspect a neuron and test your own drawing. The static site has no runtime dependencies, external data requests, model downloads or telemetry.

**Synthetic, educational - not a clinical tool.** Heartbeats uses generated single-lead traces only. Please sketch fictional examples.

[![Heartbeats after one epoch](docs/screenshots/heartbeats.png)](docs/screenshots/heartbeats.png)

## Run locally

Use Node.js 20+, npm, Python 3 and a browser with DecompressionStream support. From the repository root run

```sh
npm ci
npm run build
npm start
```

Open [the playground on port 4173](http://127.0.0.1:4173/). The build replaces `dist/` with a clean copy of `site/` and includes the image subsets. Serve it over HTTP so the modules and data can load. The static build is 7.86 MB. Each image dataset loads on first selection.

## Try it

1. Choose **Digits · MNIST**. Press **Train Step** for one shuffled mini-batch. **Finish epoch** processes the remaining examples and pauses. The round play button trains continuously until paused.
2. Click a thumbnail or use the arrows to browse held-out examples. This pauses training and unchecks **Follow batch**. Resume to watch the same example’s probabilities change. Turn following back on to see the last training example of each update.
3. The green ring marks the label. Bold text marks the top prediction. Blue weights are positive and red weights negative. Thicker lines have larger magnitudes. Each small square maps one neuron’s 784 incoming weights. **Signals** multiplies each weight by the input on that connection.
4. Click a circle to inspect its three largest contributions by magnitude, full weighted sum, bias, pre-activation z, activation and loss derivative δ. Leave it open while stepping. An unlabeled sketch has no target for δ.
5. Draw on the pad with a mouse or finger. The pad averages 10 × 10 blocks of ink into 28 × 28 pixels. **Sample** returns to the last test example. For Heartbeats, trace a fictional beat left to right with the baseline just below centre. Drawings never enter training.
6. Switching tabs pauses and saves each model, input and chart history in memory until reload. Reset or changing activation restarts the current model. Speed, learning rate and batch size are shared across tabs.

## Model and one-epoch results

The plain JavaScript MLP has 784 inputs, two hidden layers of 16 units and one output per class. It uses sigmoid by default, max-shifted softmax, cross-entropy and mini-batch SGD with mean gradients at learning rate 0.3 and batch size 16. The final batch can be shorter. Initialization uses Glorot uniform with gain 2 for sigmoid and 1 for tanh. The plots compare interval training metrics before updates with the entire test split at each checkpoint. Hover for values.

| Dataset | Train | Test | Test loss | Test accuracy |
| --- | ---: | ---: | ---: | ---: |
| [Digits · MNIST](docs/screenshots/trained.png) | 16,000 | 1,500 | 2.569 → 0.379 | 9.6% → 89.5% |
| [Doodles · Quick, Draw!](docs/screenshots/doodles.png) | 17,000 | 1,500 | 2.571 → 0.770 | 6.6% → 76.3% |
| [Heartbeats](docs/screenshots/heartbeats.png) | 1,800 | 450 | 1.291 → 0.188 | 33.3% → 95.3% |

Fixed seeds make the demo repeatable. The test sets are visible during development and training. These figures describe this demonstration. Individual predictions can be confidently wrong. For example, the network classified a sketched seven as a two in the browser check.

## Data and attribution

- **MNIST** by Yann LeCun, Corinna Cortes and Christopher J. C. Burges, via the [public CVDF mirror](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz). The repacked subset retains [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) as documented by [Keras](https://keras.io/api/datasets/mnist/). We sample equally per digit from the original train and test splits.
- **[Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset)** by Google, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The ten categories are apple, bicycle, cat, fish, house, lightning, star, sun, tree and umbrella. We read the first 2,000 records from each public `numpy_bitmap` array, exclude duplicate and nearly blank images, and sample 1,700 training and 150 disjoint test examples per category.
- **Synthetic ECG** uses no patient records. JavaScript generates one-second traces from Gaussian waves and a variable ST segment, with different random seeds for training and testing. Simulated heart rate changes P and T timing. Amplitude, peak position, QRS width, baseline wander and high-frequency noise vary within each class. The normal sinus and ST elevation templates use width parameters of 73–117 ms. The PVC template uses 115–185 ms, moves the complex earlier, omits P and reverses T. The simulator rasterizes each trace to the same 28 × 28 input grid.

The ECG score measures recognition of three shapes from a shared generator. A single beat cannot establish rhythm or timing relative to another beat. Clinical applications need independent validation on representative data, regulatory review and clinician oversight. See [Health Canada’s good machine learning practice principles](https://www.canada.ca/en/health-canada/services/drugs-health-products/medical-devices/good-machine-learning-practice-medical-device-development.html).

To rebuild the public subsets optionally run `python3 scripts/data.py` with curl and network access. The script shuffles and repacks each split as a gzip stream of records, each containing a label byte and 784 row-major grayscale bytes. Full datasets stay out of git.

## Verify

Install Chromium once with `npx playwright install chromium` if needed. Run `npm run verify` to rebuild, serve on an ephemeral loopback port and drive headless Chromium. The suite checks all 387 parameters of a small network for each activation, plus six gradients on full-size MNIST input. It compares one epoch in the desktop and 390 × 844 touch views with a seeded Node run and checks the inspector, charts, gallery, controls, tab restoration, mouse and touch drawing, layout and browser errors.

[Results](verify-results.json) store raw accuracy as a fraction and displayed accuracy as a percentage. [Screenshots](docs/screenshots/) include the [phone layout](docs/screenshots/heartbeats-mobile.png) from Chromium emulation. The [reference screenshot](docs/screenshots/original.png) was captured separately from the live original so local verification needs no external requests.

[Original study](NOTES-original.md) · [Visual comparison](COMPARISON.md) · [Arena decision](ARENA.md)

Inspired by [Ben Dicken's Neural Net Playground (benjdd.com/neural-nets)](https://benjdd.com/neural-nets)
