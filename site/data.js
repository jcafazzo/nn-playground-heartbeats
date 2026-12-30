import {random, shuffle} from './model.js'

const numbers = Array.from('0123456789')
export const labels = {
  digits:numbers, doodles:numbers,
  quick:['Apple','Bicycle','Fish','House','Star','Umbrella'],
  heart:['Normal sinus beat','PVC','ST elevation']
}

// A synthetic window with the expected R peak near 42% of its duration.
// Render to the same grayscale grid as the drawings, retaining the fine trace.
function beat(label, rng) {
  const jitter = scale => (rng()*2-1)*scale
  const shift = jitter(.03), stretch = 1+jitter(.1), gain = 1+jitter(.13)
  const phase = 6.28*rng()
  const waves = label === 1
    ? [[.23,.024,-.27],[.30,.036,.91],[.38,.04,-.57],[.62,.079,-.34]]
    : [[.215,.032,.14],[.38,.014,-.16],[.42,.014,1],[.46,.014,-.25],
       [.70,.062,label===2 ? .43 : .29]]
  const terms = waves.map(([t,w,h]) => [t+jitter(.007), w*(1+jitter(.12)), h*(1+jitter(.1))])
  const trace = new Float32Array(280)
  const pixels = new Float32Array(784)
  for (let i=0; i<trace.length; i++) {
    const t = (i/279 - .42 - shift)/stretch + .42
    let v = .035*Math.sin(6*t+phase) + jitter(.018)
    for (const [center,width,height] of terms)
      v += height*Math.exp(-.5*((t-center)/width)**2)
    if (label===2) v += .32*(Math.tanh((t-.49)*65)-Math.tanh((t-.7)*23))/2
    const y = trace[i] = 16.5 - 11*gain*v
    const previous = trace[Math.max(0,i-1)]
    const steps = Math.ceil(Math.abs(previous-y)*3)+1
    for (let k=0;k<steps;k++) {
      const cy = previous+(y-previous)*(k+1)/steps
      for(let row=Math.max(0,Math.floor(cy)-1);row<Math.min(28,cy+2);row++){
        const p = row*28+Math.floor(i/10)
        pixels[p] = Math.max(pixels[p],1-Math.abs(row+.5-cy))
      }
    }
  }
  return {label, pixels, trace}
}

export function decode(bytes) {
  if (bytes.length%785) throw new Error('Incomplete image set')
  return Array.from({length:bytes.length/785},(_,i) => ({
    label: bytes[i*785],
    pixels: Float32Array.from(bytes.subarray(i*785+1,(i+1)*785), v=>v/255)
  }))
}

export async function load(id) {
  if (id === 'heart') {
    const rng = random(707)
    const make = n => shuffle(Array.from({length:n},(_,i)=>beat(i%3,rng)),rng)
    return [make(1800),make(450)]
  }
  return Promise.all(['train','test'].map(async split=>{
    const response = await fetch('./data/'+id+'-'+split+'.gz')
    if (!response.ok) throw new Error('Missing data')
    const blob = await response.blob()
    const magic = new Uint8Array(await blob.slice(0,2).arrayBuffer())
    const bytes = magic[0]===31 && magic[1]===139
      ? await new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
      : await blob.arrayBuffer()
    return decode(new Uint8Array(bytes))
  }))
}
