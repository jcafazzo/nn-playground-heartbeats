# Image playground comparison

Both opening views were captured in light mode in headless Chromium at 1440 × 960. The reference is [Ben Dicken’s live playground](https://benjdd.com/neural-nets/).

| Original | Integrated playground |
| --- | --- |
| [![Original](docs/screenshots/original.png)](docs/screenshots/original.png) | [![Integrated desktop](docs/screenshots/desktop.png)](docs/screenshots/desktop.png) |

**What matches.** Digits · MNIST and Doodles · Quick, Draw! use the same image dimensions and classes as the reference. The network starts with two 16-unit sigmoid layers, learning rate 0.3 and batches of 16. Seven input bands feed signed weight maps. Blue and red curves show sign, with width and opacity tracking magnitude. Shading shows activation and a green ring marks the label. The right rail keeps training controls and live loss and accuracy plots together.

**What changed.** The dataset selector is a row of tabs. Test thumbnails, drawing and training share one screen. Selecting a thumbnail holds that input still while the weights change. Each tab retains its own model for the session. Heartbeats adds simulated single-lead shapes, a visible educational-use notice and a short explanation. On phones, the prediction sits below the pad, above training controls and the diagram.

**Limits.** We use smaller balanced samples, different initial weights and edge fading, and frame-sized training groups on the main thread. Every checkpoint evaluates the entire bundled test split. Hidden widths are fixed. The inspector shows the three strongest products plus the full sum, bias, z, activation, error and curve. Separate backprop lessons, architecture editing, margin and bias overlays, chart zoom and language lessons are outside this demo.

The [Doodles screenshot](docs/screenshots/doodles.png) shows a useful error after one epoch. The green ring marks the star label, while the model gives its highest probability to the sun.

[Trained digits](docs/screenshots/trained.png) · [Inspector](docs/screenshots/inspector.png) · [Heartbeats](docs/screenshots/heartbeats.png) · [Mobile](docs/screenshots/mobile.png) · [Mobile Heartbeats](docs/screenshots/heartbeats-mobile.png) · [Arena decision](ARENA.md)
