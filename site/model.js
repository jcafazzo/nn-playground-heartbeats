export function random(seed) {
  return () => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    return seed / 4294967296
  }
}

export const best = (scores) => scores.indexOf(Math.max(...scores))
export const loss = (scores, label) => -Math.log(Math.max(1e-30, scores[label]))

// Rows of W correspond to destination neurons. Reuse scratch space across examples.
function dense(inputs, units, rng, gain) {
  const weights = new Float64Array(inputs * units)
  const limit = gain * Math.sqrt(6 / (inputs + units))
  for (let i = 0; i < weights.length; i++) weights[i] = (2 * rng() - 1) * limit
  return {
    inputs,
    units,
    weights,
    dw: new Float64Array(weights.length),
    bias: new Float64Array(units),
    db: new Float64Array(units),
    z: new Float64Array(units),
    a: new Float64Array(units),
    delta: new Float64Array(units),
  }
}

export class Network {
  constructor(classes, activation = 'Sigmoid', seed = 25, inputs = 784) {
    this.rng = random(seed)
    this.activation = activation
    // Give the two sigmoid layers a wider initial range to offset their small slopes.
    const gain = activation === 'Sigmoid' ? 2 : 1
    this.layers = [
      dense(inputs, 16, this.rng, gain),
      dense(16, 16, this.rng, gain),
      dense(16, classes, this.rng, gain),
    ]
  }

  forward(input) {
    this.input = input
    for (const layer of this.layers) {
      const { weights, bias, z, a, inputs, units } = layer
      for (let j = 0; j < units; j++) {
        let sum = bias[j]
        const start = j * inputs
        for (let k = 0; k < inputs; k++) sum += weights[start + k] * input[k]
        z[j] = sum
      }
      if (layer === this.layers[2]) {
        const peak = Math.max(...z)
        let total = 0
        for (let j = 0; j < units; j++) total += a[j] = Math.exp(z[j] - peak)
        for (let j = 0; j < units; j++) a[j] /= total
      } else {
        for (let j = 0; j < units; j++)
          a[j] = this.activation === 'Sigmoid' ? 1 / (1 + Math.exp(-z[j])) : Math.tanh(z[j])
      }
      input = a
    }
    return input
  }

  // dL/dz for softmax cross-entropy is p minus the one-hot label.
  // Inspection uses this same pass without touching the batch sums.
  backward(label, accumulate = false) {
    for (let l = 2; l >= 0; l--) {
      const next = this.layers[l + 1]
      const { a, delta, dw, db, units, inputs } = this.layers[l]
      const x = l ? this.layers[l - 1].a : this.input
      for (let j = 0; j < units; j++) {
        if (next) {
          let upstream = 0
          for (let k = 0; k < next.units; k++)
            upstream += next.weights[k * units + j] * next.delta[k]
          const slope = this.activation === 'Sigmoid' ? a[j] * (1 - a[j]) : 1 - a[j] ** 2
          delta[j] = slope * upstream
        } else delta[j] = a[j] - Number(j === label)

        if (accumulate) {
          db[j] += delta[j]
          for (let k = 0; k < inputs; k++) dw[j * inputs + k] += delta[j] * x[k]
        }
      }
    }
  }

  batch(rows, start, size, rate) {
    const end = Math.min(start + size, rows.length)
    let correct = 0,
      sum = 0
    for (let i = start; i < end; i++) {
      const { pixels, label } = rows[i]
      const scores = this.forward(pixels)
      sum += loss(scores, label)
      correct += best(scores) === label
      this.backward(label, true)
    }
    const n = end - start
    for (const { weights, bias, dw, db } of this.layers) {
      for (let i = 0; i < weights.length; i++) weights[i] -= (rate * dw[i]) / n
      for (let j = 0; j < bias.length; j++) bias[j] -= (rate * db[j]) / n
      dw.fill(0)
      db.fill(0)
    }
    return { n, correct, sum }
  }

  evaluate(rows) {
    let correct = 0,
      sum = 0
    for (const { pixels, label } of rows) {
      const scores = this.forward(pixels)
      correct += best(scores) === label
      sum += loss(scores, label)
    }
    return { loss: sum / rows.length, accuracy: correct / rows.length }
  }
}

export function shuffle(rows, rng) {
  for (let i = rows.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1))
    ;[rows[i], rows[j]] = [rows[j], rows[i]]
  }
  return rows
}
