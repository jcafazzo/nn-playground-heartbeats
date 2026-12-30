import assert from 'node:assert/strict'
import { Network, loss } from '../site/model.js'

// Keep both hidden layers intact. Three inputs let us perturb every parameter.
export function checkGradients(activation) {
  const batch = [
    { pixels: [-0.4, 0.8, 0.27], label: 1 },
    { pixels: [0.84, -0.2, 0.1], label: 0 },
  ]
  const net = new Network(3, activation, 25, 3)
  const cost = () => batch.reduce((sum, row) => sum + loss(net.forward(row.pixels), row.label), 0)
  for (const row of batch) {
    net.forward(row.pixels)
    net.backward(row.label, true)
  }

  let checks = 0,
    maxError = 0
  const eps = 1e-5
  const expected = []
  for (const layer of net.layers) {
    for (const [params, gradients] of [
      [layer.weights, layer.dw],
      [layer.bias, layer.db],
    ]) {
      for (const [i, old] of params.entries()) {
        params[i] = old + eps
        const high = cost()
        params[i] = old - eps
        const low = cost()
        params[i] = old
        const numeric = (high - low) / (2 * eps)
        const error = Math.abs(numeric - gradients[i])
        assert.ok(error < 1e-7, activation + ' gradient error ' + error)
        maxError = Math.max(error, maxError)
        checks++
      }
      expected.push([params, params.map((v, i) => v - (0.3 * gradients[i]) / batch.length)])
      gradients.fill(0)
    }
  }
  const before = cost()
  // Request a full batch to exercise short-batch averaging at the epoch boundary.
  assert.equal(net.batch(batch, 0, 16, 0.3).n, batch.length)
  for (const [params, updated] of expected) assert.deepEqual(params, updated)
  assert.ok(cost() < before)
  return { checks, maxError }
}
