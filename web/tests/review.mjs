import assert from "node:assert/strict"
import { chromium } from "playwright-core"
import { preview } from "vite"

const config = { model_id: "yolo26s-ppe", device: "cpu", runtime: "pytorch", confidence_min: 0.25 }
const tally = { detected: 0, not_detected: 0, potentially_missing: 0, inconclusive: 0 }
function fixture(empty) {
  const detections = empty
    ? []
    : [
        { detection_id: 0, label: "person", score: 0.96, box: [720, 320, 890, 800] },
        { detection_id: 1, label: "helmet", score: 0.88, box: [755, 325, 810, 365] },
        { detection_id: 2, label: "no_vest", score: 0.93, box: [720, 400, 885, 570] },
      ]
  const reviews = empty
    ? []
    : [
        {
          person_detection_id: 0,
          helmet: { state: "detected", reason_code: "worn_in_region", evidence_ids: [1] },
          high_visibility_clothing: {
            state: "potentially_missing",
            reason_code: "visible_uncovered_torso",
            evidence_ids: [2],
          },
        },
      ]
  const n = reviews.length
  return {
    run_id: crypto.randomUUID(),
    config: { ...config, confidence_min: empty ? 1 : 0.25 },
    frame: {
      width_px: 1536,
      height_px: 1024,
      people_count: n,
      detections,
      reviews,
      timings: { total_ms: 42 },
      counts: {
        flagged_people: n,
        possible_missing_items: n,
        by_equipment: {
          helmet: { ...tally, detected: n },
          high_visibility_clothing: { ...tally, potentially_missing: n },
        },
      },
    },
  }
}

const server = await preview({ preview: { host: "127.0.0.1", port: 4173, open: false } })
let browser
try {
  browser = await chromium.launch({ channel: "chrome" })
  const page = await browser.newPage()
  page.setDefaultTimeout(60_000)
  const errors = []
  page.on("pageerror", (error) => errors.push(error.message))
  let requests = 0
  let cancelled = false
  let liveCalls = 0
  const origin = new URL(server.resolvedUrls.local[0]).origin
  await page.route("**/*", (route) => {
    const req = route.request()
    const url = new URL(req.url())
    if (url.origin !== origin) {
      errors.push("External request")
      return route.abort()
    }
    if (url.pathname === "/api/v1/ready")
      return route.fulfill({
        json: {
          ready: true,
          max_live_sources: 1,
          limits: { live_target_fps: 5 },
          defaults: config,
          models: [
            { model_id: config.model_id, available: true, supported_runtimes: ["pytorch", "onnx"],
              runtime_devices: { pytorch: ["cpu"], onnx: ["cpu"] } },
            { model_id: "yolo26n-ppe", available: true, supported_runtimes: ["pytorch"],
              runtime_devices: { pytorch: ["cpu"] } },
          ],
        },
      })
    if (url.pathname === "/api/v1/session")
      return route.fulfill({ json: { token: crypto.randomUUID() } })
    if (url.pathname === "/api/v1/live")
      return route.fulfill({ status: 201, json: { live_id: "example" } })
    if (url.pathname === "/api/v1/live/example") return route.fulfill({ status: 204 })
    if (url.pathname === "/api/v1/live/example/frames") {
      assert.equal(req.headers()["content-type"], "image/jpeg")
      assert.ok(req.headers()["x-request-token"])
      const sequence = Number(url.searchParams.get("sequence"))
      const capture_us = Number(url.searchParams.get("capture_us"))
      liveCalls++
      return route.fulfill({
        json: {
          live_id: "example",
          sequence,
          capture_us,
          config: { ...config, revision: 1 },
          frame: { ...fixture(false).frame, frame_index: sequence },
        },
      })
    }
    if (url.pathname.startsWith("/api/v1/videos")) {
      const upload = url.pathname === "/api/v1/videos"
      if (req.method() !== "GET") assert.ok(req.headers()["x-request-token"])
      if (upload) {
        const data = req.postDataBuffer()
        assert.ok(data.includes('filename="video.mp4"'))
        assert.ok(!data.includes("private.mp4"))
      }
      if (req.method() === "DELETE") return route.fulfill({ status: 204 })
      if (url.pathname.endsWith("/cancel")) cancelled = true
      return route.fulfill({
        status: upload ? 202 : 200,
        json: {
          state: cancelled ? "cancelled" : "running",
          config,
          job_id: "test",
          processed_frames: 3,
          expected_frames: 12,
          last_presentation_us: 200000,
          duration_us: 1200000,
          processing_fps: 10,
        },
      })
    }
    if (url.pathname === "/api/v1/detect") {
      const data = req.postDataBuffer()
      assert.ok(req.headers()["x-request-token"])
      assert.ok(data.includes('name="file"; filename="image"'))
      assert.ok(!data.includes("site-demo.png"))
      requests++
      if (requests === 2) return route.fulfill({ status: 409, json: { message: "Analysis busy" } })
      const result = fixture(data.includes('name="confidence_min"\r\n\r\n1\r\n'))
      if (data.includes('name="runtime"\r\n\r\nonnx\r\n')) result.config.runtime = "onnx"
      return route.fulfill({ json: result })
    }
    return route.continue()
  })
  const button = (name) => page.getByRole("button", { name, exact: true })
  const input = page.locator("input[type=file]")
  const person = page.locator(".person button")
  await page.goto(origin)
  await person.waitFor()
  assert.deepEqual(await page.locator(".metric strong").allInnerTexts(), ["1", "1", "0", "1"])
  await person.focus()
  await page.keyboard.press("Enter")
  await page.getByText(/Check the original image/).waitFor()
  await button("Original").click()
  assert.ok(await button("Helmet").isDisabled())
  await button("Annotated").click()
  const download = page.waitForEvent("download")
  await button("Export PNG").click()
  assert.equal(await (await download).failure(), null)
  await input.setInputFiles("public/site-demo.png")
  await button("Analyze image").waitFor()
  assert.equal(requests, 1)
  await button("Analyze image").click()
  await page.getByText(/Analysis busy/).waitFor()
  assert.equal(await person.count(), 0)
  await button("Analyze image").click()
  await person.waitFor()
  await button("Settings").click()
  await button("ONNX Runtime").click()
  await page.getByLabel("Detection model").selectOption("yolo26n-ppe")
  assert.ok(await button("ONNX Runtime").isDisabled())
  assert.equal(await button("PyTorch").getAttribute("aria-pressed"), "true")
  await button("Reset").click()
  await button("ONNX Runtime").click()
  await page.getByRole("slider").press("End")
  await button("Apply settings").click()
  await page.getByText("No people detected").waitFor()
  await page.getByText("CPU · ONNX Runtime").waitFor()
  await button("Previous").click()
  await page.getByText("CPU · PyTorch").waitFor()
  await person.waitFor()
  for (const width of [320, 390, 768, 1024, 1440]) {
    await page.setViewportSize({ width, height: 820 })
    assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth))
  }
  await button("Clear image").click()
  await input.setInputFiles({ name: "bad.jpg", mimeType: "image/jpeg", buffer: Buffer.from("invalid") })
  await page.getByRole("alert").waitFor()
  assert.equal(await page.locator("canvas").count(), 0)
  assert.equal(requests, 4)
  await button("Videos").click()
  await input.setInputFiles({ name: "bad.mp4", mimeType: "video/mp4", buffer: Buffer.from("bad") })
  await page.getByRole("alert").waitFor()
  assert.equal(await button("Analyze video").count(), 0)
  // Exercise transport and cancellation here. Codec checks use genuine MP4s in the API suite.
  await input.setInputFiles({
    name: "private.mp4",
    mimeType: "video/mp4",
    buffer: Buffer.from("0000ftypisom"),
  })
  await button("Analyze video").click()
  await page.getByText("Analyzing frames").waitFor()
  assert.ok(await button("Images").isDisabled())
  await button("Cancel analysis").click()
  await page.getByText("Analysis cancelled").waitFor()
  assert.equal(await button("Export MP4").count(), 0)
  await button("Clear video").click()
  await page.getByText("Waiting for a video").waitFor()
  await button("Images").click()
  await button("Upload image").waitFor()
  await button("Live").click()
  await page.evaluate(() => {
    Object.defineProperty(navigator, "mediaDevices", {
      value: {
        getUserMedia: async () => {
          throw new DOMException("Denied", "NotAllowedError")
        },
      },
    })
  })
  assert.equal(liveCalls, 0)
  await button("Start camera").click()
  await page.getByText("Camera permission denied").waitFor()
  await button("Remove").click()
  await page.evaluate(() => {
    const video = document.createElement("canvas")
    const stream = video.captureStream(5)
    navigator.mediaDevices.getUserMedia = async () => stream
    navigator.mediaDevices.enumerateDevices = async () => []
    window.syntheticTrack = stream.getVideoTracks()[0]
  })
  await button("Start camera").click()
  await page.waitForFunction(() => !!window.syntheticTrack.onended)
  await page.evaluate(() => window.syntheticTrack.dispatchEvent(new Event("ended")))
  await page.getByText("Camera disconnected").waitFor()
  assert.equal(await page.evaluate(() => window.syntheticTrack.readyState), "ended")
  await button("Remove").click()
  await button("Add simulation").click()
  await page.getByText(/People · 1/).waitFor()
  assert.ok(await button("Add simulation").isDisabled())
  assert.ok(liveCalls >= 1)
  await button("Stop all").click()
  await page.getByText("No cameras running").waitFor()
  assert.deepEqual(errors, [])
  console.log("Image, video and live review browser checks passed")
} finally {
  await browser?.close()
  await server.close()
}
