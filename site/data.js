import { random, shuffle } from './model.js'

const numbers = Array.from('0123456789')
export const labels = {
  digits: numbers,
  doodles: numbers,
  quick: ['Apple', 'Bicycle', 'Fish', 'House', 'Star', 'Umbrella'],
  heart: ['Normal sinus beat', 'PVC', 'ST elevation'],
}

// A synthetic window with the expected R peak near 42% of its duration.
// Render to the same grayscale grid as the drawings, retaining the fine trace.
function beat(label, rng) {
  const jitter = (scale) => (rng() * 2 - 1) * scale
  const shift = jitter(0.03),
    stretch = 1 + jitter(0.1),
    gain = 1 + jitter(0.13)
  const phase = 6.28 * rng()
  const waves =
    label === 1
      ? [
          [0.23, 0.024, -0.27],
          [0.3, 0.036, 0.91],
          [0.38, 0.04, -0.57],
          [0.62, 0.079, -0.34],
        ]
      : [
          [0.215, 0.032, 0.14],
          [0.38, 0.014, -0.16],
          [0.42, 0.014, 1],
          [0.46, 0.014, -0.25],
          [0.7, 0.062, label === 2 ? 0.43 : 0.29],
        ]
  const terms = waves.map(([t, w, h]) => [
    t + jitter(0.007),
    w * (1 + jitter(0.12)),
    h * (1 + jitter(0.1)),
  ])
  const trace = new Float32Array(280)
  const pixels = new Float32Array(784)
  for (let i = 0; i < trace.length; i++) {
    const t = (i / 279 - 0.42 - shift) / stretch + 0.42
    let v = 0.035 * Math.sin(6 * t + phase) + jitter(0.018)
    for (const [center, width, height] of terms)
      v += height * Math.exp(-0.5 * ((t - center) / width) ** 2)
    if (label === 2) v += (0.32 * (Math.tanh((t - 0.49) * 65) - Math.tanh((t - 0.7) * 23))) / 2
    const y = (trace[i] = 16.5 - 11 * gain * v)
    const previous = trace[Math.max(0, i - 1)]
    const steps = Math.ceil(Math.abs(previous - y) * 3) + 1
    for (let k = 0; k < steps; k++) {
      const cy = previous + ((y - previous) * (k + 1)) / steps
      for (let row = Math.max(0, Math.floor(cy) - 1); row < Math.min(28, cy + 2); row++) {
        const p = row * 28 + Math.floor(i / 10)
        pixels[p] = Math.max(pixels[p], 1 - Math.abs(row + 0.5 - cy))
      }
    }
  }
  return { label, pixels, trace }
}

export function decode(bytes) {
  if (bytes.length % 785) throw new Error('Incomplete image set')
  return Array.from({ length: bytes.length / 785 }, (_, i) => ({
    label: bytes[i * 785],
    pixels: Float32Array.from(bytes.subarray(i * 785 + 1, (i + 1) * 785), (v) => v / 255),
  }))
}

export async function load(id) {
  if (id === 'heart') {
    const rng = random(707)
    const make = (n) =>
      shuffle(
        Array.from({ length: n }, (_, i) => beat(i % 3, rng)),
        rng,
      )
    return [make(1800), make(450)]
  }
  return Promise.all(
    ['train', 'test'].map(async (split) => {
      const response = await fetch('./data/' + id + '-' + split + '.gz')
      if (!response.ok) throw new Error('Missing data')
      const blob = await response.blob()
      const magic = new Uint8Array(await blob.slice(0, 2).arrayBuffer())
      const bytes =
        magic[0] === 31 && magic[1] === 139
          ? await new Response(
              blob.stream().pipeThrough(new DecompressionStream('gzip')),
            ).arrayBuffer()
          : await blob.arrayBuffer()
      return decode(new Uint8Array(bytes))
    }),
  )
}
