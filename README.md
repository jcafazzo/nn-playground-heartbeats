# Neural Net Playground · Heartbeats

Train a small neural network locally, inspect a neuron, then try a drawing. The static site has no runtime dependencies, external data requests, model downloads or telemetry.

**Synthetic, educational - not a clinical tool.** Heartbeats uses generated single-lead traces only. Please sketch fictional examples.

## Run

Use Node.js 20+, npm and Python 3. From the repository root run

```sh
npm ci
npm run build
npm start
```

Open [localhost on port 4173](http://127.0.0.1:4173). The build replaces `dist/` with only the contents of `site/`. The included Netlify configuration sets the build command and publish directory. No cloud account is needed to run the demo.

## Try it

1. Choose a dataset. Click **Train Step** for one shuffled mini-batch. **Finish epoch** runs through the remaining examples and pauses. The round play button trains continuously until paused. Reset, changing tabs or changing the activation starts a fresh model. Speed, learning rate and batch controls retain their settings.
2. Follow the green ring for the correct class and bold text for the top prediction. Blue connections are positive, red negative. Thicker lines carry larger magnitudes. Each square maps one neuron's 784 incoming weights. **Signals** multiplies each weight by the current input to that connection.
3. Select a circle to inspect its three largest contributions by magnitude, full weighted sum, bias, pre-activation z, activation and loss derivative δ. Leave it open while stepping. For an unlabeled sketch there is no target to compute δ.
4. Draw directly on the pad to pause and predict, or shuffle to a held-out example. The pad averages 10 × 10 blocks of ink into 28 × 28 pixels. Under Heartbeats, choose a sample type and trace a similar shape left to right with the baseline just below centre.

## Model and subsets

The default network is 784 → 16 → 16 → classes. The plain JavaScript implementation uses sigmoid or tanh hidden activations, max-shifted softmax, cross-entropy, backpropagation and SGD with mean gradients (default 16 examples and learning rate 0.3). The last batch can be shorter. The charts show interval training metrics before updates and full held-out metrics at each checkpoint. Hover for point values. Fixed seeds make resets repeatable.

| Tab | Train | Test | Source |
| --- | ---: | ---: | --- |
| Digits | 4,000 | 600 | Balanced samples from original MNIST splits |
| MNIST Doodles | 4,000 | 600 | Different MNIST records with random shear and translation |
| Quick, Draw! | 3,600 | 600 | Apple, bicycle, fish, house, star and umbrella |
| Heartbeats | 1,800 | 450 | Normal sinus beat, PVC and ST elevation, generated at load |

The live reference pairs Digits with MNIST and Doodles with Quick, Draw! To provide four tabs, MNIST Doodles is an augmented handwriting exercise specific to this demo.

The public image subsets are checked in. Optionally regenerate them using `python3 scripts/data.py` with Python 3, curl and network access. It samples the [MNIST mirror](https://storage.googleapis.com/cvdf-datasets/mnist/train-images-idx3-ubyte.gz) (LeCun, Cortes and Burges) and requests byte ranges of [Google’s Quick, Draw! bitmaps](https://github.com/googlecreativelab/quickdraw-dataset) ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). The latter use the first 600 records per category for training and next 100 for testing. Records are shuffled and repacked as a label byte followed by 784 grayscale bytes, gzip-compressed per split. Full sources stay out of git.

The beat generator combines Gaussian waves with varying timing, amplitude, width, noise and baseline drift. The PVC template moves the main complex earlier in the window, broadens it, omits P and reverses T. The third template raises the segment after the spike. These are deliberately simplified patterns. The same generator supplies both splits, so high scores measure template recognition. A single image cannot establish beat-to-beat timing or clinical performance. See the [PVC morphology overview](https://pmc.ncbi.nlm.nih.gov/articles/PMC7001138/) and [Health Canada guidance on clinical evidence for machine learning devices](https://www.canada.ca/content/dam/hc-sc/documents/services/drugs-health-products/medical-devices/application-information/guidance-documents/pre-market-guidance-machine-learning-enabled-medical-devices/pre-market-guidance-machine-learning-enabled-medical-devices.pdf#page=19).

## Verify

Install Chromium once with `npx playwright install chromium` if needed. Run `npm run verify` to rebuild, serve on an ephemeral loopback port, check gradients, and drive the site in headless Chromium. The test compares UI metrics with a separate seeded run of the same model, checks mouse and emulated touch input, and writes [results](verify-results.json) and [screenshots](docs/screenshots/). Accuracy in the raw results is a fraction. Displayed accuracy is a percentage.

[Original study](NOTES-original.md) · [Side-by-side comparison](COMPARISON.md)

Inspired by [Ben Dicken's Neural Net Playground (benjdd.com/neural-nets)](https://benjdd.com/neural-nets)
