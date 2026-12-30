import { best } from './model.js'
export const $ = (id) => document.getElementById(id)
export const percent = (x) => Number((100 * x).toFixed(1)) + '%'
const dark = () => document.documentElement.classList.contains('dark')
const color = (key) => getComputedStyle(document.documentElement).getPropertyValue('--' + key)
function surface(canvas) {
  const w = canvas.clientWidth,
    h = canvas.clientHeight,
    d = devicePixelRatio
  canvas.width = w * d
  canvas.height = h * d
  const c = canvas.getContext('2d')
  c.scale(d, d)
  return { c, w, h }
}
function place(el, x, y, size) {
  el.style.left = x + 'px'
  if (y != null) el.style.top = y + 'px'
  if (size) el.style.width = el.style.height = size + 'px'
  $('nodes').append(el)
}
function tag(type, cls, text = '') {
  const el = document.createElement(type)
  el.className = cls
  el.textContent = text
  return el
}
function dot(c, x, y, r, fill) {
  c.fillStyle = fill
  c.beginPath()
  c.arc(x, y, r, 0, Math.PI * 2)
  c.fill()
}

export class Diagram {
  constructor(names, redraw) {
    this.names = names
    this.redraw = redraw
    this.signals = false
    this.layout()
    $('close').onclick = () => this.select(null)
    $('lines').parentElement.onclick = (e) => {
      if (e.target === $('nodes')) this.select(null)
    }
  }
  select(node) {
    this.selected = this.selected === node ? null : node
    $('inspector').hidden = !this.selected
    this.redraw()
  }
  layout() {
    const { w, h, c } = surface($('lines'))
    this.c = c
    const small = (this.small = matchMedia('(max-width:670px)').matches)
    const columns = small ? [0.2, 0.475, 0.69] : [0.37, 0.592, 0.814]
    const step = Math.min((h - 61) / 16, 55)
    this.diameter = Math.min(step * 0.8, w * (small ? 0.067 : 0.047))
    this.maps = []
    this.outputs = []
    $('nodes').replaceChildren()
    if (!small) place(tag('div', 'heading', 'Input · 28 × 28'), 0.135 * w)
    this.nodes = columns.map((fraction, l) => {
      const x = w * fraction,
        n = l === 2 ? this.names.length : 16
      const space = l === 2 ? Math.min((h - 80) / n, step * (n === 10 ? 1.38 : 2.5)) : step
      const title = l === 2 ? 'Output · ' + n : 'Hidden ' + (l + 1) + ' · 16'
      place(tag('div', 'heading', title), l === 2 ? w * (small ? 0.79 : 0.88) : x)
      return Array.from({ length: n }, (_, j) => {
        const y = (h + 35) / 2 + (j - (n - 1) / 2) * space
        const btn = tag('button', 'node')
        const name =
          l === 2 ? 'Output · ' + this.names[j] : 'Layer ' + (l + 1) + ' · Neuron ' + (j + 1)
        btn.setAttribute('aria-label', name)
        btn.title = name
        const node = { x, y, btn, name, l, j }
        btn.onclick = () => this.select(node)
        place(btn, x, y, this.diameter)
        if (l === 0) {
          const map = tag('canvas', 'map')
          map.width = map.height = 28
          this.maps.push(map.getContext('2d'))
          place(map, x - this.diameter - 6, y, this.diameter)
          map.onclick = btn.onclick
          map.style.cursor = 'pointer'
        }
        if (l === 2) {
          const row = tag('div', 'output' + (this.names[j].length > 1 ? ' named' : ''))
          const bar = tag('em', '')
          bar.append(tag('i', ''))
          row.append(tag('span', '', this.names[j]), bar, tag('span', ''))
          row.onclick = btn.onclick
          place(row, x + this.diameter / 2 + (small ? 9 : 12), y)
          this.outputs.push(row)
        }
        return node
      })
    })
    if (this.selected) this.selected = this.nodes[this.selected.l][this.selected.j]
    this.start = small ? 0 : w * 0.027
    this.span = small ? Math.min(w * 0.11, 50) : w * 0.21
    this.mid = small
      ? (h + 35) / 2
      : $('pad').getBoundingClientRect().top +
        $('pad').clientHeight / 2 -
        $('graph').getBoundingClientRect().top
  }
  render(model, sample) {
    const c = this.c,
      d = this.diameter
    c.clearRect(0, 0, c.canvas.width, c.canvas.height)
    const night = dark(),
      sel = this.selected
    const positive = color('pos'),
      negative = color('neg')
    const blue = [37, 125, 255],
      red = [255, 67, 65]
    const line = (x, y, endX, endY, v, active) => {
      const m = Math.min(1, Math.abs(v))
      c.globalAlpha = Math.min(1, (0.035 + 0.57 * m ** 2.4) * (sel ? (active ? 1.8 : 0.09) : 1))
      c.strokeStyle = v >= 0 ? positive : negative
      c.lineWidth = (0.45 + 2.18 * m ** 1.35) * (this.small ? 0.68 : 1)
      const handle = (endX - x) * 0.39
      c.beginPath()
      c.moveTo(x, y)
      c.bezierCurveTo(x + handle, y, endX - handle, endY, endX, endY)
      c.stroke()
    }
    for (const [l, layer] of model.layers.entries()) {
      const src = l ? model.layers[l - 1].a : sample.pixels
      const values = layer.weights.map((v, i) => (this.signals ? v * src[i % src.length] : v))
      let energy = 0,
        peak = 0
      for (const v of values) {
        energy += v * v
        peak = Math.max(peak, Math.abs(v))
      }
      const scale = Math.max(1e-8, Math.min(peak, 3.2 * Math.sqrt(energy / values.length)))
      const bands = new Float32Array(16 * 7)
      if (!l) for (let i = 0; i < values.length; i++) bands[Math.floor(i / 112)] += values[i]
      const bandScale = Math.max(1e-8, Math.max(...bands.map(Math.abs)) * 0.8)
      for (const node of this.nodes[l]) {
        const { x, y, btn, j } = node
        const intensity = Math.abs(layer.a[j])
        const gray = Math.round(night ? 48 + 200 * intensity : 234 - 211 * intensity)
        btn.style.background = 'rgb(' + [gray, gray, gray] + ')'
        btn.style.filter = 'drop-shadow(0 1px ' + intensity * 6 + 'px #0002)'
        btn.setAttribute('aria-pressed', sel === node)
        btn.classList.toggle('truth', l === 2 && sample.label === j)
        if (l) {
          for (const prev of this.nodes[l - 1])
            line(
              prev.x + d / 2,
              prev.y,
              x - d / 2,
              y,
              values[j * 16 + prev.j] / scale,
              sel === prev || sel === node,
            )
        } else {
          for (let k = 0; k < 7; k++)
            line(
              this.start,
              this.mid + (this.span * (k - 3)) / 7,
              x - d * 1.5 - 7,
              y,
              bands[j * 7 + k] / bandScale,
              sel === node,
            )
          const ctx = this.maps[j],
            tile = ctx.createImageData(28, 28)
          for (let i = 0; i < 784; i++) {
            const v = values[j * 784 + i] / scale
            const rgb = v >= 0 ? blue : red
            const a = Math.min(1, Math.abs(v) * 0.91)
            const bg = night ? 25 : 255
            for (let k = 0; k < 3; k++) tile.data[i * 4 + k] = bg * (1 - a) + a * rgb[k]
            tile.data[i * 4 + 3] = 255
          }
          ctx.putImageData(tile, 0, 0)
          ctx.canvas.style.opacity = sel && sel !== node ? 0.35 : 1
        }
        if (l === 2) {
          const row = this.outputs[j]
          row.classList.toggle('winner', best(layer.a) === j)
          row.querySelector('i').style.width = percent(intensity)
          row.lastChild.textContent = percent(intensity)
        }
      }
    }
    if (sel) this.inspect(model, sample.label)
  }
  inspect(model, label) {
    const { x, y, l, j, name } = this.selected,
      box = $('inspector')
    const { z, a, bias, delta } = model.layers[l]
    const activation = l === 2 ? 'Softmax' : model.activation
    $('title').textContent = name
    $('formula').textContent = activation + ' · ' + (l ? '16 inputs' : '784 pixels')
    // Expose the strongest contributions to the selected pre-activation.
    const inputs = l ? model.layers[l - 1].a : model.input
    const products = Array.from(inputs, (v, i) => {
      const weight = model.layers[l].weights[j * inputs.length + i]
      return [v, weight, v * weight]
    }).sort((a, b) => Math.abs(b[2]) - Math.abs(a[2]))
    $('details').innerHTML =
      '<span>Input</span><span>× Weight</span><span>Top terms</span>' +
      products
        .slice(0, 3)
        .flat()
        .map((v) => '<span>' + v.toFixed(3) + '</span>')
        .join('')
    const data = {
      'Weighted sum': z[j] - bias[j],
      Bias: bias[j],
      'Total z': z[j],
      Activation: a[j],
      'Error δ': label == null ? null : delta[j],
    }
    box.querySelector('dl').innerHTML = Object.entries(data)
      .map(([key, v]) => '<dt>' + key + '</dt><dd>' + (v == null ? '—' : v.toFixed(5)) + '</dd>')
      .join('')
    $('deltaNote').textContent =
      label == null
        ? 'Error δ needs a labeled sample.'
        : 'Error δ measures how loss changes with z.'
    const { w, h, c } = surface($('curve'))
    const radius = Math.max(5, Math.abs(z[j]) + 1)
    const rest = Array.from(z).reduce((s, v, i) => s + (i === j ? 0 : Math.exp(v)), 0)
    const curve = (t) =>
      l === 2
        ? 1 / (1 + rest * Math.exp(-t))
        : activation === 'Tanh'
          ? Math.tanh(t)
          : 1 / (1 + Math.exp(-t))
    const py = (v) => 6 + (h - 12) * (activation === 'Tanh' ? (1 - v) / 2 : 1 - v)
    c.strokeStyle = color('line')
    c.beginPath()
    c.moveTo(w / 2, 0)
    c.lineTo(w / 2, h)
    c.moveTo(0, py(0))
    c.lineTo(w, py(0))
    c.stroke()
    c.beginPath()
    for (let i = 0; i < w; i++) c.lineTo(i, py(curve(radius * ((2 * i) / w - 1))))
    c.lineWidth = 2
    c.strokeStyle = color('ink')
    c.stroke()
    dot(c, (w * (1 + z[j] / radius)) / 2, py(a[j]), 4.5, color('accent'))
    const width = $('graph').clientWidth
    const left = x > width / 2 ? x - 265 : x + 35
    box.style.left = Math.max(6, Math.min(width - 236, left)) + 'px'
    box.style.top =
      Math.max(
        6,
        Math.min($('graph').clientHeight - box.offsetHeight - 6, y - box.offsetHeight / 2),
      ) + 'px'
  }
}

export function plot(id, history) {
  const { w, h, c } = surface($(id))
  const accuracy = id === 'accuracyPlot'
  const key = accuracy ? 'accuracy' : 'loss'
  const max = accuracy
    ? 1
    : Math.ceil(2 * Math.max(...history.map((p) => Math.max(p.train?.loss || 0, p.test.loss)))) /
        2 || 0.5
  const end = Math.max(0.1, Math.ceil(history.at(-1).epoch * 10) / 10)
  const px = (t) => 38 + (t / end) * (w - 51)
  const py = (v) => h - 24 - ((h - 38) * v) / max
  c.font = '11px system-ui'
  c.fillStyle = color('muted')
  c.strokeStyle = color('line')
  c.textAlign = 'right'
  for (let i = 0; i <= 4; i++) {
    const v = (max * i) / 4,
      y = py(v)
    c.fillText(accuracy ? percent(v) : v.toFixed(2), 32, y + 4)
    c.beginPath()
    c.moveTo(38, y)
    c.lineTo(w - 13, y)
    c.stroke()
  }
  for (let i = 0; i <= 4; i++) {
    const t = (end * i) / 4
    c.textAlign = i === 4 ? 'right' : 'center'
    c.fillText(+t.toFixed(3) + (i === 4 ? (end === 1 ? ' epoch' : ' ep') : ''), px(t), h - 7)
  }
  const canvas = $(id)
  const format = (value) => (accuracy ? percent(value) : value.toFixed(2))
  const tip = canvas.nextElementSibling
  canvas.onpointerleave = () => {
    tip.hidden = true
  }
  canvas.onpointermove = (e) => {
    const t = ((e.offsetX - 38) / (w - 51)) * end
    const sample = history.reduce((a, b) => (Math.abs(b.epoch - t) < Math.abs(a.epoch - t) ? b : a))
    tip.textContent =
      'Epoch ' +
      sample.epoch.toFixed(3) +
      ' · Train ' +
      (sample.train ? format(sample.train[key]) : '–') +
      ' · Test ' +
      format(sample.test[key])
    tip.hidden = false
  }
  for (const series of ['train', 'test']) {
    const stroke = color(series)
    c.beginPath()
    let last
    for (const p of history) {
      if (!p[series]) continue
      last = p[series][key]
      c.lineTo(px(p.epoch), py(last))
    }
    c.strokeStyle = stroke
    c.lineWidth = 2
    c.stroke()
    if (last != null) dot(c, px(history.at(-1).epoch), py(last), 3, stroke)
    $(id + series).textContent = last == null ? '–' : format(last)
  }
}
