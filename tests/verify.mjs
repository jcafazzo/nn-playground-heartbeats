import { chromium } from 'playwright'
import assert from 'node:assert/strict'
import { createServer } from 'node:http'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { gunzipSync } from 'node:zlib'
import { extname } from 'node:path'
import { decode, load, labels } from '../site/data.js'
import { Network, shuffle, loss } from '../site/model.js'

const types = {
  '.html': 'text/html',
  '.js': 'text/javascript',
  '.css': 'text/css',
  '.gz': 'application/gzip',
  '.svg': 'image/svg+xml',
}
const server = createServer(async (req, res) => {
  const path = req.url === '/' ? '/index.html' : req.url
  try {
    if (!/^\/(data\/)?[a-z.-]+$/.test(path)) throw Error()
    const file = await readFile('dist' + path)
    res.writeHead(200, { 'Content-Type': types[extname(path)] })
    res.end(file)
  } catch {
    res.writeHead(404)
    res.end()
  }
})
await mkdir('docs/screenshots', { recursive: true })
await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve))
const url = 'http://127.0.0.1:' + server.address().port
const errors = []
const results = { browser: '', datasets: {}, errors }
let browser
async function open(mobile) {
  const page = await browser.newPage(
    mobile
      ? { viewport: { width: 390, height: 844 }, hasTouch: true, isMobile: true }
      : { viewport: { width: 1440, height: 960 } },
  )
  page.on('pageerror', (error) => errors.push(error.message))
  page.on('console', (msg) => {
    if (msg.type() === 'error') errors.push(msg.text())
  })
  page.on('requestfailed', (req) => errors.push(req.url()))
  await page.goto(url)
  await page.waitForSelector('#step:enabled')
  return page
}
async function select(page, id) {
  await page.click('[data-id="' + id + '"]')
  await page.waitForSelector('#step:enabled')
  assert.equal(await page.locator('.node').count(), 32 + labels[id].length)
  assert.equal(await page.locator('#progress').innerText(), '0%')
  assert.equal(await page.locator('#counter').innerText(), 'Epoch 1')
  if (id === 'heart')
    assert.match(await page.innerText('#source'), /Synthetic, educational - not a clinical tool/)
}
async function shot(page, name) {
  await page.screenshot({ path: 'docs/screenshots/' + name + '.png', fullPage: true })
}
async function inspect(page, touch = false) {
  const button = page.locator('.node').nth(5)
  if (touch) await button.tap()
  else await button.click()
  await page.waitForSelector('#inspector')
  const data = await page
    .locator('#inspector dt')
    .evaluateAll((items) =>
      Object.fromEntries(
        items.map((el) => [el.textContent, Number(el.nextElementSibling.textContent)]),
      ),
    )
  for (const label of ['Bias', 'Total z', 'Error δ', 'Activation'])
    assert.ok(Number.isFinite(data[label]), label)
  assert.ok(Math.abs(data['Weighted sum'] + data.Bias - data['Total z']) < 0.00003)
  assert.ok(Math.abs(1 / (1 + Math.exp(-data['Total z'])) - data.Activation) < 0.00002)
  await page.click('#close')
  return data
}
async function measure(page) {
  return page.evaluate(() => ({
    loss: Number(document.getElementById('lossPlottest').textContent),
    accuracyPct: parseFloat(document.getElementById('accuracy').textContent),
  }))
}
async function draw(page, touch = false) {
  const outputs = page.locator('.output span:last-child')
  const before = await outputs.allInnerTexts()
  const pad = page.locator('#pad')
  await pad.scrollIntoViewIfNeeded()
  const box = await pad.boundingBox()
  const path = [
    [0.05, 0.59],
    [0.2, 0.59],
    [0.23, 0.54],
    [0.26, 0.59],
    [0.36, 0.59],
    [0.42, 0.18],
    [0.46, 0.68],
    [0.5, 0.58],
    [0.63, 0.58],
    [0.7, 0.47],
    [0.77, 0.58],
    [0.95, 0.59],
  ].map(([x, y]) => ({ x: box.x + box.width * x, y: box.y + box.height * y }))
  if (touch) {
    const session = await page.context().newCDPSession(page)
    for (const [i, point] of path.entries())
      await session.send('Input.dispatchTouchEvent', {
        type: i ? 'touchMove' : 'touchStart',
        touchPoints: [point],
      })
    await session.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] })
    await session.detach()
  } else {
    await page.mouse.move(path[0].x, path[0].y)
    await page.mouse.down()
    for (const { x, y } of path) await page.mouse.move(x, y)
    await page.mouse.up()
  }
  assert.equal(await page.innerText('#label'), 'Your sketch')
  const after = await outputs.allInnerTexts()
  assert.notDeepEqual(after, before)
  assert.ok(Math.abs(after.reduce((s, v) => s + parseFloat(v), 0) - 100) < 0.6)
  assert.ok(await page.textContent('#guess'))
  const ink = await pad.evaluate((el) => {
    const ctx = el.getContext('2d')
    return [25, 117, 245].every((x) =>
      ctx.getImageData(x, 0, 1, 280).data.some((v, i) => i % 4 === 0 && v < 70),
    )
  })
  assert.ok(ink, 'Full stroke is visible')
  await page.click('#clear')
  assert.notDeepEqual(await outputs.allInnerTexts(), after)
  return true
}
async function fits(page) {
  const bad = await page.evaluate(() => {
    const rects = [...document.querySelectorAll('button,canvas,select,.output,.heading')].map(
      (el) => [el, el.getBoundingClientRect()],
    )
    return rects
      .filter(
        ([el, r]) =>
          r.width &&
          (r.left < -1 || r.right > innerWidth + 1 || el.scrollWidth > el.clientWidth + 2),
      )
      .map(([el]) => el.outerHTML.slice(0, 90))
  })
  assert.deepEqual(bad, [])
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
}

// Compare analytic gradients to centred differences, including the input layer.
function checkGradient(row) {
  for (const activation of ['Sigmoid', 'Tanh']) {
    const m = new Network(10, activation)
    m.forward(row.pixels)
    m.backward(row.label, true)
    for (const layer of m.layers) {
      const i = layer.dw.reduce((k, v, j) => (Math.abs(v) > Math.abs(layer.dw[k]) ? j : k), 0)
      const w = layer.weights[i]
      const at = (x) => {
        layer.weights[i] = x
        return loss(m.forward(row.pixels), row.label)
      }
      const numeric = (at(w + 0.005) - at(w - 0.005)) / 0.01
      layer.weights[i] = w
      assert.ok(Math.abs(numeric - layer.dw[i]) < 0.0001)
    }
  }
}

try {
  browser = await chromium.launch({ headless: true })
  results.browser = 'Chromium ' + browser.version()
  const desktop = await open(false),
    mobile = await open(true)
  await shot(desktop, 'desktop')
  for (const id of Object.keys(labels)) {
    const [train, test] =
      id === 'heart'
        ? await load(id)
        : await Promise.all(
            ['train', 'test'].map(async (s) =>
              decode(gunzipSync(await readFile('dist/data/' + id + '-' + s + '.gz'))),
            ),
          )
    if (id === 'digits') checkGradient(train[0])
    const net = new Network(labels[id].length)
    const before = net.evaluate(test)
    shuffle(train, net.rng)
    for (let i = 0; i < train.length; i += 16) net.batch(train, i, 16, 0.3)
    const after = net.evaluate(test)
    await select(desktop, id)
    await fits(desktop)
    const baseline = await measure(desktop)
    const initial = await inspect(desktop)
    await desktop.click('#step')
    assert.equal(
      parseFloat(await desktop.innerText('#progress')),
      Number((1600 / train.length).toFixed(1)),
    )
    assert.notDeepEqual(await inspect(desktop), initial)
    await desktop.click('#epoch')
    await desktop.waitForSelector('#step:enabled', { timeout: 60000 })
    assert.equal(await desktop.innerText('#counter'), 'Epoch 1')
    assert.equal(await desktop.innerText('#progress'), '100%')
    const final = await measure(desktop)
    assert.ok(final.loss < baseline.loss && final.accuracyPct > baseline.accuracyPct)
    for (const [ui, ref] of [
      [baseline, before],
      [final, after],
    ]) {
      assert.ok(Math.abs(ui.loss - ref.loss) < 0.0051)
      assert.ok(Math.abs(ui.accuracyPct - 100 * ref.accuracy) < 0.051)
    }
    console.log(id, baseline, final)
    if (id === 'heart') await shot(desktop, 'heartbeats')
    if (id === 'digits') {
      await shot(desktop, 'trained')
      await desktop.locator('.node').nth(11).click()
      await shot(desktop, 'inspector')
      await desktop.keyboard.press('Escape')
    }
    const inspector = await inspect(desktop)
    await desktop.click('.node.truth')
    const values = await desktop.locator('#inspector dd').allTextContents()
    assert.ok(Math.abs(Number(values[3]) - 1 - Number(values[4])) < .00002)
    await desktop.click('#close')
    await desktop.hover('#lossPlot')
    assert.match(await desktop.innerText('#lossPlot + output'), /Epoch .*Train .*Test /)
    const mouse = await draw(desktop)
    await desktop.click('#reset')
    await desktop.waitForSelector('#step:enabled')
    assert.deepEqual(await measure(desktop), baseline)
    await select(mobile, id)
    await fits(mobile)
    if (id === 'digits') await shot(mobile, 'mobile')
    if (id === 'heart') {
      await mobile.tap('#epoch')
      await mobile.waitForSelector('#step:enabled')
      await shot(mobile, 'heartbeats-mobile')
    }
    if (id === 'heart') {
      for (const [i, label] of labels.heart.entries()) {
        await mobile.locator('#beats button').nth(i).tap()
        assert.equal(await mobile.innerText('#guess'), label)
      }
    }
    const touch = await draw(mobile, true)
    await mobile.tap('#next')
    await inspect(mobile, true)
    results.datasets[id] = {
      train: train.length,
      test: test.length,
      epochs: 1,
      before,
      after,
      displayed: { baseline, final },
      inspector,
      mouse,
      touch,
    }
  }
  for (const width of [320, 375, 430, 670, 671, 768, 960, 961, 1024, 1280]) {
    await desktop.setViewportSize({ width, height: 850 })
    await desktop.waitForTimeout(100)
    await fits(desktop)
  }
  await desktop.click('#signals')
  await desktop.click('#theme')
  await desktop.click('#play')
  await desktop.waitForSelector('#play[aria-label="Pause"]')
  await desktop.click('#play')
  await desktop.waitForSelector('#step:enabled')
  assert.deepEqual(errors, [])
  await writeFile('verify-results.json', JSON.stringify(results, null, 2) + '\n')
  console.log('All checks passed')
} finally {
  await browser?.close()
  server.close()
}
