import { mediaForm, sessionHeaders, type Settings, type Result } from "./review"

export type VideoJob = {
  job_id: string
  run_id: string
  config: Settings
  model_version: string
  state: "running" | "finalizing" | "cancelling" | "cancelled" | "completed" | "failed"
  expected_frames: number | null
  processed_frames: number
  last_presentation_us: number | null
  duration_us: number
  processing_fps: number
  error: { message: string } | null
}
export type Moment = Pick<Result["frame"], "counts" | "people_count"> & {
  frame_index: number
  presentation_us: number
  duration_us: number
}
export const active = (job?: VideoJob) =>
  !!job && ["running", "finalizing", "cancelling"].includes(job.state)
export const videoPath = (job: VideoJob) => "/api/v1/videos/" + job.job_id
export const describe = (e: unknown) => (e instanceof Error ? e.message : "Video processing failed.")
export function clock(us: number) {
  const ms = Math.round(us / 1000)
  return (
    Math.floor(ms / 60000) +
    ":" +
    String(Math.floor(ms / 1000) % 60).padStart(2, "0") +
    "." +
    String(ms % 1000).padStart(3, "0")
  )
}
export class ExpiredReview extends Error {}
export async function read<T>(path: string, signal?: AbortSignal): Promise<T> {
  const r = await fetch(path, { signal })
  const body = await r.json()
  if (r.status === 404) throw new ExpiredReview(body.message ?? "Review unavailable.")
  if (!r.ok) throw new Error(body.message ?? "Review unavailable.")
  return body
}
export async function change(job: VideoJob, cancel = false) {
  const response = await fetch(videoPath(job) + (cancel ? "/cancel" : ""), {
    method: cancel ? "POST" : "DELETE",
    headers: await sessionHeaders(),
  })
  if (response.ok || response.status === 404 || (cancel && response.status === 409)) return
  throw new Error("Could not update this video. Retry the operation.")
}
export async function upload(
  file: File,
  config: Settings,
  progress: (n: number) => void,
  signal: AbortSignal,
) {
  const headers = await sessionHeaders(signal)
  signal.throwIfAborted()
  return new Promise<VideoJob>((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open("POST", "/api/v1/videos")
    for (const [key, value] of Object.entries(headers)) xhr.setRequestHeader(key, value)
    xhr.responseType = "json"
    const abort = () => xhr.abort()
    signal.addEventListener("abort", abort, { once: true })
    xhr.upload.onload = () => signal.removeEventListener("abort", abort)
    xhr.onabort = () => reject(new Error("Upload cancelled."))
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) progress(Math.floor((100 * e.loaded) / e.total))
    }
    xhr.onload = () => {
      if (xhr.status === 202 && xhr.response?.job_id) resolve(xhr.response)
      else reject(new Error(xhr.response?.message ?? "Choose a supported H.264 MP4."))
    }
    xhr.onerror = xhr.ontimeout = () =>
      reject(new Error("Video upload interrupted. Check the local service."))
    xhr.timeout = 125000
    xhr.send(mediaForm(file, config, "video.mp4"))
  })
}
