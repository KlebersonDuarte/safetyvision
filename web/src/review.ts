export type Settings = { model_id: string; runtime: string; device: string; confidence_min: number }
export type Ready = {
  ready: boolean
  max_live_sources: number
  available_live_slots: number
  limits: {
    live_target_fps: number
    live_batch: number
    live_pytorch_sources: number
    live_onnx_sources: number
  }
  gpu: string | null
  defaults: Settings
  models: {
    model_id: string
    runtime_devices: Record<string, string[]>
    supported_runtimes: string[]
    available: boolean
    reason: string | null
  }[]
}

export function runtimeName(runtime: string) {
  return runtime === "onnx" ? "ONNX Runtime" : "PyTorch"
}

export function sourceLimit(ready?: Ready, config?: Settings) {
  if (!ready || config?.device !== "cuda" || config.model_id !== "yolo26s-ppe") return 1
  return config.runtime === "onnx" ? ready.limits.live_onnx_sources : ready.limits.live_pytorch_sources
}
export type Box = [number, number, number, number]
export type Label = "person" | "helmet" | "vest" | "no_helmet" | "no_vest"
export type Detection = { detection_id: number; label: Label; box: Box; score: number }
export const states = {
  detected: "Detected",
  potentially_missing: "Potentially missing",
  not_detected: "Not detected",
  inconclusive: "Inconclusive",
}
export type Assessment = {
  state: keyof typeof states
  reason_code: string
  evidence_ids: number[]
  region: Box
}
type Review = { person_detection_id: number; helmet: Assessment; high_visibility_clothing: Assessment }
type Tally = Record<keyof typeof states, number>
export type Result = {
  config: Settings
  run_id: string
  model_version: string
  frame: {
    frame_index: number
    tracks?: {
      person_detection_id: number
      track: number
      resumed: boolean
      possible_duplicate_of?: number
    }[]
    width_px: number
    height_px: number
    people_count: number
    detections: Detection[]
    reviews: Review[] | null
    counts: {
      flagged_people: number
      possible_missing_items: number
      by_equipment: { helmet: Tally; high_visibility_clothing: Tally }
    } | null
    timings: { total_ms: number; inference_ms: number }
  }
}
export const labels = {
  person: "Person",
  helmet: "Helmet",
  vest: "High-visibility clothing",
  no_helmet: "Possible missing helmet",
  no_vest: "Possible missing high-visibility clothing",
}
export const colors = { person: "#6944ed", helmet: "#1672dd", vest: "#008661", missing: "#ca4a09" }
export type Layer = keyof typeof colors
export const layer = (label: Label): Layer =>
  label === "no_helmet" || label === "no_vest" ? "missing" : label
export const pct = (score: number) => Math.round(score * 100) + "%"
export function modelName(id: string) {
  return (
    (
      {
        "yolo26s-ppe": "YOLO26s · PPE",
        "yolo26n-ppe": "YOLO26n · PPE",
        "yolo26n-coco": "YOLO26n · People only",
      } as Record<string, string>
    )[id] ?? id
  )
}
export function persons(result?: Result) {
  const f = result?.frame
  return (f?.detections ?? [])
    .filter((d) => d.label === "person")
    .sort((a, b) => a.box[0] - b.box[0])
    .map((d, i) => {
      const track = f?.tracks?.find((t) => t.person_detection_id === d.detection_id)
      return {
        ...d,
        name: track ? "Track #" + track.track : "Person " + String(i + 1).padStart(2, "0"),
        duplicate: track?.possible_duplicate_of,
        review: f?.reviews?.find((r) => r.person_detection_id === d.detection_id),
      }
    })
}
export function reason(item: Assessment) {
  const reasons: Record<string, string> = {
    worn_in_region: "Equipment aligned with the expected body region.",
    visible_uncovered_head: "An uncovered head was detected. Check the original image.",
    visible_uncovered_torso: "An uncovered torso was detected. Check the original image.",
    ambiguous_owner: "The evidence could belong to another person.",
    conflicting_evidence: "The detected cues disagree.",
    no_qualifying_evidence: "Insufficient evidence to determine presence or absence.",
    low_visibility: "The region is too small, unclear or obstructed.",
    uncertain_position: "The item may not be worn.",
    region_cropped: "Part of the region is outside the image.",
  }
  return reasons[item.reason_code] ?? item.reason_code.replaceAll("_", " ")
}
const url = "/api/v1/"
const headers = { "X-SafetyVision": "local" }
export async function readiness(): Promise<Ready> {
  const response = await fetch(url + "ready")
  if (![200, 503].includes(response.status)) throw new Error("Local service unavailable.")
  return response.json()
}
export async function sessionHeaders(signal?: AbortSignal) {
  const session = await fetch(url + "session", { method: "POST", headers, signal })
  if (!session.ok) throw new Error("Could not open a local session.")
  const { token } = await session.json()
  return { ...headers, "X-Request-Token": token }
}
export function mediaForm(file: File, config: Settings, name: string) {
  const form = new FormData()
  form.append("file", file, name)
  for (const key of ["model_id", "runtime", "device", "confidence_min"] as const)
    form.append(key, String(config[key]))
  return form
}
export async function detect(file: File, config: Settings, signal: AbortSignal): Promise<Result> {
  const response = await fetch(url + "detect", {
    method: "POST",
    signal,
    body: mediaForm(file, config, "image"),
    headers: await sessionHeaders(signal),
  })
  const payload = await response.json()
  if (!response.ok) throw new Error(payload.message ?? "Analysis failed. Try again.")
  return payload
}

export async function preview(file: File) {
  if (!file.size || file.size > 10 * 1024 ** 2) throw new Error("Choose a non-empty image up to 10 MiB.")
  const bytes = new DataView(await file.arrayBuffer())
  const invalid = new Error("Choose a valid JPEG or PNG image.")
  if (bytes.byteLength < 24) throw invalid
  let w = 0,
    h = 0
  if (bytes.getUint32(0) === 0x89504e47 && bytes.getUint32(4) === 0x0d0a1a0a) {
    w = bytes.getUint32(16)
    h = bytes.getUint32(20)
  } else if (bytes.getUint16(0) === 0xffd8) {
    let pos = 2
    while (pos + 9 < bytes.byteLength && bytes.getUint8(pos) === 255) {
      if (bytes.getUint8(pos + 1) === 255) {
        pos++
        continue
      }
      const marker = bytes.getUint8(pos + 1)
      if ([192, 193, 194, 195, 197, 198, 199, 201, 202, 203, 205, 206, 207].includes(marker)) {
        w = bytes.getUint16(pos + 7)
        h = bytes.getUint16(pos + 5)
        break
      }
      pos += bytes.getUint16(pos + 2) + 2
    }
  }
  if (!w || !h) throw invalid
  if (w * h > 20_000_000) throw new Error("Choose an image of 20 megapixels or less.")
  const image = new Image()
  image.src = URL.createObjectURL(file)
  try {
    await image.decode()
    if (image.naturalWidth * image.naturalHeight !== w * h) throw invalid
    return image
  } catch {
    URL.revokeObjectURL(image.src)
    throw invalid
  }
}
