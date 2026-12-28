import { useEffect, useRef, useState } from "react"
import {
  HardHat,
  Shirt,
  Users,
  TriangleAlert,
  ClipboardList,
  ChevronDown,
  CircleCheck,
  CircleHelp,
  AlertCircle,
  Info,
  ScanLine,
} from "lucide-react"
import {
  labels,
  layer,
  colors,
  pct,
  persons,
  states,
  reason,
  type Box,
  type Assessment,
  type Result,
} from "./review"

export function Metrics({
  result,
  moment,
}: {
  result?: Result
  moment?: Pick<Result["frame"], "counts" | "people_count">
}) {
  const { counts, people_count } = moment ?? result?.frame ?? {}
  return (
    <div className="metrics">
      {[
        { label: "People detected", icon: Users, value: people_count, tone: "violet" },
        {
          label: "Helmets detected",
          icon: HardHat,
          value: counts?.by_equipment.helmet.detected,
          tone: "blue",
        },
        {
          label: "High-vis clothing",
          icon: Shirt,
          value: counts?.by_equipment.high_visibility_clothing.detected,
          tone: "teal",
        },
        {
          label: "People to review",
          icon: TriangleAlert,
          value: counts?.flagged_people,
          tone: "orange",
        },
      ].map(({ label, icon: Icon, value, tone }) => (
        <div className={"panel metric " + tone} key={label}>
          <span className="metric-icon">
            <Icon />
          </span>
          <div>
            <span>{label}</span>
            <strong>{value ?? "—"}</strong>
          </div>
        </div>
      ))}
    </div>
  )
}

function Crop({ image, box }: { image: HTMLImageElement; box: Box }) {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const [x, y, r, b] = box
    const canvas = ref.current!
    const draw = canvas.getContext("2d")!
    const w = Math.min(
      image.naturalWidth,
      image.naturalHeight * 0.86,
      Math.max((r - x) * 1.1, (b - y) * 0.57),
    )
    draw.drawImage(
      image,
      Math.min(image.naturalWidth - w, Math.max(0, (x + r - w) / 2)),
      Math.min(image.naturalHeight - w / 0.86, Math.max(0, y - w * 0.08)),
      w,
      w / 0.86,
      0,
      0,
      132,
      154,
    )
  }, [image, box])
  return <canvas ref={ref} aria-hidden="true" width="132" height="154" />
}

function Detail({ name, item, result }: { name: string; item: Assessment; result: Result }) {
  const state = item.state
  const Icon =
    state === "detected" ? CircleCheck : state === "potentially_missing" ? AlertCircle : CircleHelp
  const scores = item.evidence_ids.map((i) => result.frame.detections[i].score)
  return (
    <div className="detail">
      <div className={state}>
        <Icon />
        {name}
        <strong>{states[state]}</strong>
      </div>
      <p>
        {reason(item)} {scores.length > 0 && "Confidence " + pct(Math.max(...scores)) + "."}
      </p>
    </div>
  )
}

export function ReviewPanel({
  result,
  selected,
  select,
  image,
}: {
  result?: Result
  selected: number | null
  select: (id: number | null) => void
  image?: HTMLImageElement
}) {
  const [only, setOnly] = useState(false)
  const frame = result?.frame
  const counts = frame?.counts
  const items = persons(result)
  const sum = (state: "inconclusive" | "not_detected") =>
    counts && counts.by_equipment.helmet[state] + counts.by_equipment.high_visibility_clothing[state]
  return (
    <aside className="panel reviews">
      <div className="panel-heading">
        <h2>
          <ClipboardList />
          Person review
        </h2>
        {!!counts?.flagged_people && (
          <button
            className="filter"
            aria-pressed={only}
            onClick={() => {
              select(null)
              setOnly(!only)
            }}
          >
            {only ? "Show all" : "Flagged only"}
          </button>
        )}
      </div>
      {!items.length && (
        <div className="no-review">
          <ScanLine />
          {result ? "No people detected" : "Run an analysis to review people."}
        </div>
      )}
      <div className="people">
        {items.map((p) => {
          const id = p.detection_id,
            open = selected === id
          const { helmet, high_visibility_clothing: vest } = p.review ?? {}
          const flag = [helmet, vest].some((s) => s?.state === "potentially_missing")
          const both = helmet?.state === "detected" && vest?.state === "detected"
          if (only && !flag) return null
          return (
            <div key={id} className={"person" + (open ? " expanded" : "")}>
              <button aria-expanded={open} onClick={() => select(open ? null : id)}>
                {image && <Crop image={image} box={p.box} />}
                <span className="person-text">
                  <span className="person-heading">
                    {p.name}
                    <span className={"badge " + (flag ? "flag" : both ? "good" : "neutral")}>
                      {flag
                        ? "Review"
                        : both
                          ? "Both detected"
                          : p.review
                            ? "Unresolved"
                            : "Person only"}
                    </span>
                  </span>
                  {helmet && vest ? (
                    <>
                      {(
                        [
                          [HardHat, "Helmet", helmet],
                          [Shirt, "High-vis clothing", vest],
                        ] as const
                      ).map(([Icon, name, item]) => (
                        <span key={name} className={"item " + item.state}>
                          <Icon />
                          {name}
                          <span>{states[item.state]}</span>
                        </span>
                      ))}
                    </>
                  ) : (
                    <span className="item">Person confidence {pct(p.score)}</span>
                  )}
                  {p.duplicate && (
                    <span className="item potentially_missing">
                      <CircleHelp />
                      Possible duplicate of track #{p.duplicate}
                    </span>
                  )}
                </span>
                <ChevronDown className="chevron" />
              </button>
              {open && result && p.review && (
                <div className="details">
                  <Detail item={p.review.helmet} name="Helmet" result={result} />
                  <Detail
                    item={p.review.high_visibility_clothing}
                    name="High-vis clothing"
                    result={result}
                  />
                </div>
              )}
            </div>
          )
        })}
      </div>
      {counts && (
        <div className="tallies">
          <h3>Equipment summary</h3>
          <div>
            Potentially missing <b>{counts.possible_missing_items}</b>
          </div>
          <div>
            Not detected <b>{sum("not_detected")}</b>
          </div>
          <div>
            Inconclusive <b>{sum("inconclusive")}</b>
          </div>
        </div>
      )}
      <div className="notice">
        <Info />
        <span>
          {frame && !counts
            ? "People-only model. PPE was not assessed."
            : "For human review only. A missed detection does not mean equipment is absent."}
        </span>
      </div>
    </aside>
  )
}

export function List({ result }: { result: Result }) {
  const counts = result.frame.counts
  return (
    <details className="panel list">
      <summary>
        All detections ({result.frame.detections.length})<ChevronDown />
      </summary>
      {counts && (
        <div className="scroll">
          <table aria-label="Review counts by equipment">
            <thead>
              <tr>
                <th>Equipment</th>
                {Object.values(states).map((s) => (
                  <th key={s}>{s}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {(["helmet", "high_visibility_clothing"] as const).map((k) => (
                <tr key={k}>
                  <td>{k === "helmet" ? "Helmet" : "High-vis clothing"}</td>
                  {(Object.keys(states) as (keyof typeof states)[]).map((s) => (
                    <td key={s}>{counts.by_equipment[k][s]}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <div className="scroll">
        <table>
          <thead>
            <tr>
              <th>Class</th>
              <th>Confidence</th>
              <th>Box in pixels · left, top, right, bottom</th>
            </tr>
          </thead>
          <tbody>
            {result.frame.detections.map((d) => (
              <tr key={d.detection_id}>
                <td>
                  <i style={{ background: colors[layer(d.label)] }} />
                  {labels[d.label]}
                </td>
                <td>{(100 * d.score).toFixed(2)}%</td>
                <td>{d.box.map((v) => v.toFixed(1)).join(", ")}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </details>
  )
}
