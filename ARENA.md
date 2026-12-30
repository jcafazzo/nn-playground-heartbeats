# Arena decision

**Keep A as the base.** Its opening view, network, training controls and defaults are closer to [Ben Dicken’s playground](https://benjdd.com/neural-nets/). Use B’s example browser, clearer Heartbeats introduction and more thorough numerical tests. The final demo keeps both original image tasks and adds one synthetic ECG task.

| Criterion | A · 8e32eae | B · 4ececda (local) |
| --- | --- | --- |
| Fidelity | Light theme, sigmoid, learning rate 0.3, batch 16, seven input bands. Extra tilted MNIST tab. | Dark theme, tanh, rate 0.08, batch 16, eight bands. Extra UCI digits tab. |
| UX | Continuous play, step, finish epoch, weight maps and detailed inspector. Switching tabs resets progress. | Clickable examples, previous/next, optional batch following, retained runs, ECG banner and phone prediction strip. |
| Correctness tests | Six centred differences on real input, UI vs seeded model, inspection and touch checks | 387 weight and bias differences on a two-example batch, inspection, touch and training control checks |
| Static build | 2.66 MB | 1.23 MB |
| One-epoch test accuracy | MNIST 63.7%, tilted MNIST 34.5%, six doodle classes 83.2%, synthetic beats 100% | UCI 79.5%, MNIST 84.0%, five doodle classes 83.25%, synthetic beats 99.67% |

These are the candidates’ recorded results. The subsets, class counts and ECG generators differ, so the scores cannot rank the implementations directly.

## Grafts from B

- Adapted the two-example finite-difference test to A’s MLP, using double precision for parameters and activations. It now checks every weight and bias for both sigmoid and tanh, plus the actual averaged update on a short batch. A’s six full-input checks remain.
- Added clickable test thumbnails and previous/next buttons. The strip pages through the entire test set. Each ECG page includes all three shapes.
- Added **Follow batch** and per-tab model, sketch, example and chart state. Following starts on to preserve A’s behaviour. Selecting a thumbnail pins that input while training continues on the training split.
- Moved the synthetic-use notice and explainer above the workspace. On phones, a prediction strip sits immediately below the pad and examples.
- Adapted B’s NumPy header validation and duplicate and nearly blank sketch filtering, separate ECG seeds, and browser checks for external requests and missing sketch targets.

## Integration results

The [verified run](verify-results.json) reached **89.5%** on MNIST, **76.3%** on ten Quick, Draw! categories and **95.3%** on synthetic beats after one epoch. The larger balanced subsets fit in a **7.86 MB** static build. A wider sigmoid initialization helped learning with the original controls unchanged. Variable beat timing, amplitudes, widths and noise make the ECG classes less separable. These scores describe this seeded demonstration only.

[Data and reproduction](README.md) · [Visual comparison](COMPARISON.md)
