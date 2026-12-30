import { Network, best, shuffle } from './model.js'
import { load, labels } from './data.js'
import { $, percent, Diagram, plot } from './visuals.js'

let dataset, names, train, test, model, diagram, sample, order
let cursor,
  completed,
  history,
  totals,
  sampleIndex,
  running,
  frame,
  version = 0
let speed = 3,
  rate = 0.3,
  batchSize = 16
const pad = $('pad'),
  paper = pad.getContext('2d')
const ink = document.createElement('canvas')
ink.width = ink.height = 280
const pen = ink.getContext('2d', { willReadFrequently: true })
let pointer = null,
  last
const settings = [
  ['Speed', [1, 2, 3, 6], (v) => (speed = v), 2, ['Slow', 'Steady', 'Fast', 'Max']],
  ['Learning rate', [0.01, 0.03, 0.1, 0.3, 0.5, 1], (v) => (rate = v), 3],
  ['Batch size', [1, 4, 8, 16, 32, 64], (v) => (batchSize = v), 3],
]
for (const [label, values, apply, initial, titles = values] of settings) {
  const row = document.createElement('div')
  row.className = 'row'
  row.innerHTML =
    '<label>' +
    label +
    '</label><button aria-label="Decrease ' +
    label +
    '">−</button><b></b><button aria-label="Increase ' +
    label +
    '">+</button>'
  let index = initial
  function change(direction) {
    index += direction
    apply(values[index])
    row.querySelector('b').textContent = titles[index]
    row.children[1].disabled = index === 0
    row.children[3].disabled = index === values.length - 1
  }
  row.children[1].onclick = () => change(-1)
  row.children[3].onclick = () => change(1)
  change(0)
  $('settings').append(row)
}
for (const title of ['Loss', 'Accuracy']) {
  const id = title.toLowerCase() + 'Plot'
  $('plots').insertAdjacentHTML(
    'beforeend',
    '<div class="plot"><div><b>' +
      title +
      '</b><span>Train</span><b id="' +
      id +
      'train"></b><span>Test</span><b id="' +
      id +
      'test"></b></div><canvas id="' +
      id +
      '" aria-label="' +
      title +
      ' by epoch"></canvas><output hidden></output></div>',
  )
}

function renderPad() {
  const night = document.documentElement.classList.contains('dark')
  paper.fillStyle = night ? '#1a1a1c' : '#ffffff'
  paper.fillRect(0, 0, 280, 280)
  paper.fillStyle = night ? '#fff' : '#17171a'
  if (dataset === 'heart') {
    paper.strokeStyle = night ? '#473337' : '#fadede'
    for (let i = 0; i < 280; i += 10) {
      paper.lineWidth = i % 50 === 0 ? 1.5 : 0.6
      paper.beginPath()
      paper.moveTo(i, 0)
      paper.lineTo(i, 280)
      paper.moveTo(0, i)
      paper.lineTo(280, i)
      paper.stroke()
    }
  }
  if (sample.trace) {
    paper.strokeStyle = night ? '#6debd0' : '#006e60'
    paper.lineWidth = 3
    paper.beginPath()
    sample.trace.forEach((y, x) => paper.lineTo(x, y * 10))
    paper.stroke()
  } else if (sample.label == null) {
    paper.drawImage(ink, 0, 0)
  } else {
    for (const [i, value] of sample.pixels.entries()) {
      if (!value) continue
      paper.globalAlpha = value
      paper.fillRect((i % 28) * 10, Math.floor(i / 28) * 10, 10, 10)
    }
    paper.globalAlpha = 1
  }
}

function show() {
  if (!model) return
  const scores = model.forward(sample.pixels)
  if (sample.label != null) model.backward(sample.label)
  $('label').innerHTML =
    sample.label == null ? 'Your sketch' : 'Label <b>' + names[sample.label] + '</b>'
  $('drawLabel').textContent = sample.label == null ? 'Sample' : 'Draw'
  $('guess').textContent = names[best(scores)]
  $('confidence').textContent = percent(Math.max(...scores))
  renderPad()
  diagram.render(model, sample)
}
function stats(updatePlots = true) {
  const point = history.at(-1)
  $('accuracy').textContent = percent(point.test.accuracy)
  $('counter').textContent = 'Epoch ' + (completed + 1)
  $('total').textContent = 'of ' + train.length.toLocaleString('en-US')
  $('progress').textContent = percent(cursor / train.length)
  $('fill').style.width = percent(cursor / train.length)
  if (!updatePlots) return
  plot('lossPlot', history)
  plot('accuracyPlot', history)
}

function record() {
  const { n, sum, correct } = totals
  history.push({
    epoch: completed + cursor / train.length,
    test: model.evaluate(test),
    train: n ? { loss: sum / n, accuracy: correct / n } : null,
  })
  totals = { n: 0, sum: 0, correct: 0 }
  if (history.length > 1000) history = history.filter((_, i) => i % 2 === 0)
}
function pause() {
  cancelAnimationFrame(frame)
  running = false
  $('play').textContent = '▶'
  $('play').setAttribute('aria-label', 'Train continuously')
  $('play').title = 'Train continuously'
  $('step').disabled = $('epoch').disabled = !model
  if (model && totals.n) {
    record()
    stats()
    show()
  }
}

function advance(single = false) {
  if (cursor === train.length) {
    completed++
    cursor = 0
    shuffle(order, model.rng)
  }
  const count = single ? 1 : speed
  for (let i = 0; i < count && cursor < train.length; i++) {
    const batch = model.batch(order, cursor, batchSize, rate)
    cursor += batch.n
    totals.sum += batch.sum
    totals.correct += batch.correct
    totals.n += batch.n
  }
  sample = order[cursor - 1]
  const atEnd = cursor === train.length
  const updatePlots = single || atEnd || totals.n >= train.length / 30
  if (updatePlots) record()
  stats(updatePlots)
  show()
  if (single || (atEnd && running === 'epoch')) pause()
  else frame = requestAnimationFrame(() => advance())
}
function run(mode) {
  if (running) return pause()
  running = mode
  $('play').textContent = 'Ⅱ'
  $('play').setAttribute('aria-label', 'Pause')
  $('play').title = 'Pause'
  $('step').disabled = $('epoch').disabled = true
  advance()
}

async function choose(id) {
  pause()
  const request = ++version
  model = null
  pointer = null
  dataset = id
  names = labels[id]
  $('inspector').hidden = true
  $('label').textContent = 'Loading…'
  for (const button of document.querySelectorAll('nav button'))
    button.setAttribute('aria-pressed', button.dataset.id === id)
  for (const key of ['play', 'epoch', 'step', 'next', 'clear', 'draw']) $(key).disabled = true
  $('health').hidden = $('beats').hidden = id !== 'heart'
  $('credit').hidden = id !== 'quick'
  $('source').textContent = {
    digits: 'MNIST · 28 × 28',
    doodles: 'MNIST · tilted and shifted',
    quick: 'Quick, Draw! · 6 categories',
    heart: 'Synthetic, educational - not a clinical tool',
  }[id]
  try {
    const rows = await load(id)
    if (request !== version) return
    ;[train, test] = rows
    model = new Network(names.length, $('activation').value)
    order = shuffle(train.slice(), model.rng)
    cursor = completed = 0
    history = []
    for (const tip of document.querySelectorAll('.plot output')) tip.hidden = true
    totals = { n: 0, sum: 0, correct: 0 }
    sampleIndex = test.findIndex(
      (s) => s.label === { digits: 4, doodles: 2, quick: 4, heart: 0 }[id],
    )
    sample = test[sampleIndex]
    diagram = new Diagram(names, show)
    $('weights').setAttribute('aria-pressed', true)
    $('signals').setAttribute('aria-pressed', false)
    for (const key of ['play', 'epoch', 'step', 'next', 'clear', 'draw']) $(key).disabled = false
    record()
    refresh()
  } catch (error) {
    if (request === version) $('label').textContent = 'Load failed. Reset to retry.'
    console.error(error)
  }
}
function refresh() {
  if (!model) return
  diagram.layout()
  stats()
  show()
}
new ResizeObserver(refresh).observe($('graph'))
window.addEventListener('resize', refresh)
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && diagram) diagram.select(null)
})
for (const button of document.querySelectorAll('nav button'))
  button.onclick = () => choose(button.dataset.id)
$('reset').onclick = $('activation').onchange = () => choose(dataset)
$('theme').onclick = () => {
  const night = document.documentElement.classList.toggle('dark')
  $('theme').setAttribute('aria-pressed', night)
  pen.globalCompositeOperation = 'source-in'
  pen.fillStyle = night ? 'white' : '#17171a'
  pen.fillRect(0, 0, 280, 280)
  pen.globalCompositeOperation = 'source-over'
  refresh()
}
for (const button of [$('weights'), $('signals')])
  button.onclick = () => {
    if (!model) return
    diagram.signals = button === $('signals')
    $('weights').setAttribute('aria-pressed', !diagram.signals)
    $('signals').setAttribute('aria-pressed', diagram.signals)
    show()
  }
$('play').onclick = () => run('continuous')
$('epoch').onclick = () => run('epoch')
$('step').onclick = () => advance(true)
function pick(label) {
  if (!model) return
  pause()
  do {
    sampleIndex = (sampleIndex + 1) % test.length
  } while (label != null && test[sampleIndex].label !== label)
  sample = test[sampleIndex]
  show()
}
$('next').onclick = () => pick()
Array.from($('beats').children).forEach((button, i) => (button.onclick = () => pick(i)))

function clear() {
  pause()
  pen.clearRect(0, 0, 280, 280)
  sample = { pixels: new Float32Array(784), label: null }
  show()
}
$('clear').onclick = clear
$('draw').onclick = () => (sample.label == null ? pick() : clear)
function point(event) {
  const box = pad.getBoundingClientRect()
  return [
    ((event.clientX - box.left) * 280) / box.width,
    ((event.clientY - box.top) * 280) / box.height,
  ]
}
function draw(event) {
  if (pointer !== event.pointerId) return
  const pos = point(event)
  pen.lineCap = 'round'
  pen.strokeStyle = document.documentElement.classList.contains('dark') ? 'white' : '#17171a'
  pen.lineWidth = dataset === 'heart' ? 9 : dataset === 'quick' ? 15 : 24
  pen.beginPath()
  pen.moveTo(...last)
  pen.lineTo(pos[0] + 0.01, pos[1])
  pen.stroke()
  last = pos
  const bytes = pen.getImageData(0, 0, 280, 280).data
  const grid = new Float32Array(784)
  for (let y = 0; y < 280; y++)
    for (let x = 0; x < 280; x++)
      grid[Math.floor(y / 10) * 28 + Math.floor(x / 10)] += bytes[4 * (280 * y + x) + 3]
  sample = { label: null, pixels: grid.map((v) => Math.min(1, (v * 1.3) / 25500)) }
  show()
}
pad.onpointerdown = (e) => {
  if (!model || pointer != null) return
  pause()
  if (sample.label != null) clear()
  pointer = e.pointerId
  pad.setPointerCapture(pointer)
  last = point(e)
  draw(e)
}
pad.onpointermove = draw
pad.onlostpointercapture =
  pad.onpointercancel =
  pad.onpointerup =
    (e) => {
      if (e.pointerId === pointer) pointer = null
    }
choose('digits')
