# Image playground comparison

Both opening views were captured in Chromium at 1440 × 960. The reference screenshot is from [Ben Dicken’s live playground](https://benjdd.com/neural-nets/).

| Original | Candidate A |
| --- | --- |
| [![Original](docs/screenshots/original.png)](docs/screenshots/original.png) | [![Candidate A](docs/screenshots/desktop.png)](docs/screenshots/desktop.png) |

**Matches.** A large white network surface sits beside the training rail. The input fans out through seven bands to signed weight maps. Two 16-unit sigmoid layers lead to output probabilities. Blue and red curves encode sign, width and opacity encode strength, grayscale tracks activation, and a green ring marks the target. The inspector shows products, sums, bias, z, activation, error and a curve. Training starts at 0.3 with batches of 16. The live charts compare train and test values.

**Differences.** The reference has two image datasets. Candidate A exposes four tabs, separating out a tilted MNIST subset and adding procedural ECGs. Drawing is available directly on the input. The phone view moves the pad and prediction above the diagram. Training runs in frame-sized groups on the main thread, using smaller datasets and the entire bundled test split. Initial weights, edge fading and training curves differ.

**Scope.** Candidate A fixes the layer sizes and shows the three strongest input products in the inspector. It omits the reference’s separate backprop walkthrough, architecture editing, margin and bias overlays, test gallery, chart zoom and language lessons.

[After training](docs/screenshots/trained.png) · [Inspector](docs/screenshots/inspector.png) · [Heartbeats](docs/screenshots/heartbeats.png) · [Mobile](docs/screenshots/mobile.png) · [Mobile Heartbeats](docs/screenshots/heartbeats-mobile.png)
