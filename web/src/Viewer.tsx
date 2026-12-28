import { useEffect, useRef, useState } from "react"
import { Download, Expand, ImageIcon, Minimize2, Trash2, Check } from "lucide-react"
import { colors, layer, pct, persons, type Layer, type Result } from "./review"

export type Source = { image: HTMLImageElement; file: File; sample: boolean }
const legend: Record<Layer, string> = {
  person: "Person",
  helmet: "Helmet",
  vest: "High-vis clothing",
  missing: "Possible absence",
}

function paint(
  canvas: HTMLCanvasElement,
  source: Source,
  result: Result | undefined,
  layers: Layer[],
  selected: number | null,
  exporting = false,
) {
  const img = source.image
  const w = img.naturalWidth,
    h = img.naturalHeight
  const unit = Math.min(w / 420, Math.max(w / 790, h / 620))
  const height = h + (exporting ? unit * 52 : 0)
  const scale = Math.min(1, 2400 / Math.max(w, height))
  canvas.width = Math.max(1, Math.round(w * scale))
  canvas.height = Math.max(1, Math.round(height * scale))
  const ctx = canvas.getContext("2d")!
  ctx.scale(canvas.width / w, canvas.height / height)
  ctx.fillStyle = "white"
  ctx.fillRect(0, 0, w, h)
  ctx.drawImage(img, 0, 0, w, h)
  if (!result) return
  const people = persons(result)
  const focus = people.find((p) => p.detection_id === selected)
  const evidence = [
    focus?.detection_id,
    ...(focus?.review?.helmet.evidence_ids ?? []),
    ...(focus?.review?.high_visibility_clothing.evidence_ids ?? []),
  ]
  const order = [...result.frame.detections].sort(
    (a, b) => Number(b.label === "person") - Number(a.label === "person"),
  )
  for (const d of order) {
    const key = layer(d.label)
    if (!layers.includes(key)) continue
    const [x, y, r, b] = d.box
    const color = colors[key]
    ctx.globalAlpha = focus && !evidence.includes(d.detection_id) ? 0.26 : 1
    ctx.lineWidth = unit * (focus?.detection_id === d.detection_id ? 3.5 : 2.4)
    ctx.strokeStyle = color
    ctx.strokeRect(x, y, r - x, b - y)
  }
  for (const d of people) {
    if (!layers.includes("person")) break
    const [x, y] = d.box
    ctx.globalAlpha = focus && selected !== d.detection_id ? 0.26 : 1
    const caption = d.name + "   " + pct(d.score)
    ctx.font = "600 " + 12.5 * unit + "px Inter, sans-serif"
    const width = ctx.measureText(caption).width + 16 * unit
    const left = Math.max(0, Math.min(x - unit, w - width)),
      top = Math.max(0, y - 24 * unit)
    ctx.fillStyle = colors.person
    ctx.beginPath()
    ctx.roundRect(left, top, width, 24 * unit, [4 * unit, 4 * unit, 4 * unit, 0])
    ctx.fill()
    ctx.fillStyle = "#fff"
    ctx.textBaseline = "middle"
    ctx.fillText(caption, left + 8 * unit, top + 12.5 * unit)
  }
  ctx.globalAlpha = 1
  if (exporting) {
    ctx.fillStyle = "#161d34"
    ctx.fillRect(0, h, w, unit * 52)
    ctx.font = "600 " + 12 * unit + "px Inter, sans-serif"
    ctx.fillStyle = "white"
    ctx.textBaseline = "middle"
    ctx.fillText(
      "SafetyVision    /    Human review only    /    " +
        result.config.model_id +
        "    /    " +
        pct(result.config.confidence_min) +
        " threshold",
      unit * 10,
      h + 14 * unit,
      w - 20 * unit,
    )
    const keys = (Object.keys(legend) as Layer[]).filter((k) =>
      result.frame.detections.some((d) => layer(d.label) === k),
    )
    keys.forEach((key, i) => {
      const x = unit * 10 + (i * w) / keys.length
      ctx.fillStyle = colors[key]
      ctx.fillRect(x, h + 30 * unit, 12 * unit, 12 * unit)
      ctx.fillStyle = "white"
      ctx.fillText(legend[key], x + 18 * unit, h + 36 * unit, w / keys.length - 32 * unit)
    })
  }
}

export function Viewer({
  source,
  result,
  selected,
  select,
  clear,
  busy,
}: {
  source: Source
  result?: Result
  selected: number | null
  select: (id: number | null) => void
  clear: () => void
  busy: boolean
}) {
  const ref = useRef<HTMLCanvasElement>(null)
  const panel = useRef<HTMLElement>(null)
  const [original, setOriginal] = useState(false)
  const [full, setFull] = useState(false)
  const [layers, setLayers] = useState(Object.keys(legend) as Layer[])
  const [save, setSave] = useState("")
  useEffect(() => {
    const change = () => setFull(document.fullscreenElement === panel.current)
    document.addEventListener("fullscreenchange", change)
    return () => document.removeEventListener("fullscreenchange", change)
  }, [])
  useEffect(() => {
    let current = true
    const draw = () => {
      if (current && ref.current)
        paint(ref.current, source, original ? undefined : result, layers, selected)
    }
    draw()
    document.fonts.ready.then(draw)
    return () => {
      current = false
    }
  }, [source, result, original, layers, selected])
  function download() {
    const canvas = document.createElement("canvas")
    paint(canvas, source, result, Object.keys(legend) as Layer[], null, true)
    canvas.toBlob((blob) => {
      if (!blob) {
        setSave("Export failed")
        return
      }
      const a = document.createElement("a")
      a.href = URL.createObjectURL(blob)
      a.download = "safetyvision-review.png"
      a.click()
      setTimeout(() => URL.revokeObjectURL(a.href), 30000)
      setSave("Download started")
      setTimeout(() => setSave(""), 3000)
    })
  }
  return (
    <section className="panel viewer" ref={panel}>
      <div className="panel-heading">
        <h2>
          <ImageIcon />
          Image preview
        </h2>
        <div className="actions">
          {result && (
            <div className="switch">
              {["Original", "Annotated"].map((label, i) => (
                <button
                  key={label}
                  aria-pressed={original === (i === 0)}
                  onClick={() => setOriginal(!i)}
                >
                  {label}
                </button>
              ))}
            </div>
          )}
          <button
            className="icon"
            title="Toggle fullscreen"
            aria-label="Toggle fullscreen"
            onClick={() => (full ? document.exitFullscreen() : panel.current?.requestFullscreen())}
          >
            {full ? <Minimize2 /> : <Expand />}
          </button>
        </div>
      </div>
      <div className="stage">
        <canvas
          ref={ref}
          role="img"
          aria-label={
            original ? "Original image" : "Image review. Detection details follow the preview."
          }
          onClick={(e) => {
            if (original || !result) return
            const b = e.currentTarget.getBoundingClientRect()
            const x = ((e.clientX - b.left) / b.width) * result.frame.width_px,
              y = ((e.clientY - b.top) / b.height) * result.frame.height_px
            const target = persons(result).find(
              ({ box: [l, t, r, u] }) => x >= l && x <= r && y >= t && y <= u,
            )
            select(target?.detection_id === selected ? null : (target?.detection_id ?? null))
          }}
        />
        {busy && (
          <div role="status" className="progress">
            <span />
            Analyzing image…
          </div>
        )}
      </div>
      {result && (
        <div className="legend">
          {(Object.keys(legend) as Layer[]).map((key) => (
            <button
              key={key}
              aria-pressed={layers.includes(key)}
              disabled={original}
              onClick={() =>
                setLayers(layers.includes(key) ? layers.filter((l) => l !== key) : [...layers, key])
              }
            >
              <i
                style={{
                  background: layers.includes(key) ? colors[key] : "white",
                  borderColor: colors[key],
                }}
              >
                {layers.includes(key) && <Check />}
              </i>
              {legend[key]}
            </button>
          ))}
        </div>
      )}
      <div className="filebar">
        <span>
          {source.sample ? "Synthetic sample" : "Local image"}
          <b>·</b>
          {source.image.naturalWidth} × {source.image.naturalHeight}
        </span>
        <div className="actions">
          <span role="status">{save}</span>
          {result && (
            <button className="flat" onClick={download}>
              <Download />
              Export PNG
            </button>
          )}
          <button className="icon" aria-label="Clear image" title="Clear image" onClick={clear}>
            <Trash2 />
          </button>
        </div>
      </div>
    </section>
  )
}
