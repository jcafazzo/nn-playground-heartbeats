import { random, shuffle } from './model.js'

const numbers = Array.from('0123456789')
export const labels = {
  digits: numbers,
  quick: [
    'Apple',
    'Bicycle',
    'Cat',
    'Fish',
    'House',
    'Lightning',
    'Star',
    'Sun',
    'Tree',
    'Umbrella',
  ],
  heart: ['Normal sinus beat', 'PVC', 'ST elevation'],
}

// One synthetic second. Rate modulates timing, never the class label.
function beat(label, rng) {
  const jitter = (scale) => (rng() * 2 - 1) * scale
  const rr = 60 / (78 + jitter(26))
  const pvc = label === 1
  const peak = 0.42 + jitter(0.055) - (pvc ? 0.08 + jitter(0.04) : 0)
  const gain = 1 + jitter(0.28)
  // Shared boundary between narrow and broad complexes (in seconds).
  const width = pvc ? 0.15 + jitter(0.035) : 0.095 + jitter(0.022)
  const tPeak = 0.29 * Math.sqrt(rr) + jitter(0.025)
  const tHeight = 0.29 + jitter(0.115)
  const st = label === 2 ? 0.23 + jitter(0.11) : jitter(0.05)
  const waves = pvc
    ? [
        [-0.42 * width, 0.18 * width, -0.25 + jitter(0.13)],
        [0, 0.23 * width, 0.94 + jitter(0.12)],
        [0.45 * width, 0.23 * width, -0.55 + jitter(0.19)],
        [tPeak, 0.07 + jitter(0.018), -tHeight],
      ]
    : [
        [-0.19 * Math.sqrt(rr) + jitter(0.015), 0.03, 0.13 + jitter(0.06)],
        [-0.34 * width, 0.13 * width, -0.16 + jitter(0.07)],
        [0, 0.135 * width, 1 + jitter(0.11)],
        [0.36 * width, 0.14 * width, -0.27 + jitter(0.1)],
        [tPeak, 0.055 + jitter(0.014), tHeight],
      ]
  const phase = 2 * Math.PI * rng()
  const drift = 0.06 + jitter(0.045)
  const frequency = 0.6 + jitter(0.35)
  // Approximate high-frequency muscle noise with bounded sample jitter.
  const noise = 0.03 + jitter(0.022)
  const trace = new Float32Array(280)
  const pixels = new Float32Array(784)
  for (let i = 0; i < trace.length; i++) {
    const t = i / 279 - peak
    let v = drift * Math.sin(2 * Math.PI * frequency * t + phase) + jitter(noise)
    for (const [center, spread, height] of waves)
      v += height * Math.exp(-0.5 * ((t - center) / spread) ** 2)
    if (!pvc) v += (st * (Math.tanh((t - 0.58 * width) * 80) - Math.tanh((t - tPeak) * 24))) / 2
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
  return Array.from({ length: bytes.length / 785 }, (_, i) => {
    const start = i * 785
    const pixels = new Float32Array(784)
    for (let j = 0; j < pixels.length; j++) pixels[j] = bytes[start + 1 + j] / 255
    return { label: bytes[start], pixels }
  })
}

export async function load(id) {
  if (id === 'heart') {
    const make = (n, seed) => {
      const rng = random(seed)
      return shuffle(
        Array.from({ length: n }, (_, i) => beat(i % 3, rng)),
        rng,
      )
    }
    return [make(1800, 707), make(450, 708)]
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
